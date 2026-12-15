#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ctranslate2/devices.h>
#include <ctranslate2/models/whisper.h>

using namespace ctranslate2;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
  try {
    if (argc != 6 && argc != 7)
      throw std::invalid_argument("label model features float16|float32 warm_samples [full]");
    const std::string label = argv[1], precision = argv[4];
    const int samples = std::stoi(argv[5]);
    const bool full = argc == 7 && std::string(argv[6]) == "full";
    models::ModelLoader loader(argv[2]);
    loader.device = Device::MPS;
    loader.compute_type = precision == "float16" ? ComputeType::FLOAT16 : ComputeType::FLOAT32;
    ReplicaPoolConfig config;
    config.num_threads_per_replica = 4;
    models::Whisper model(loader, config);
    std::vector<float> data(4 * 80 * 3000);
    std::ifstream file(argv[3], std::ios::binary);
    file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
    if (!file || file.peek() != std::ifstream::traits_type::eof())
      throw std::runtime_error("Expected four 80x3000 float32 feature windows");
    for (const dim_t batch : {1, 8}) {
      if (precision == "float32" && batch != 1)
        continue;
      std::vector<float> values;
      for (dim_t i = 0; i < batch; ++i) {
        const auto begin = data.begin() + (i % 4) * 80 * 3000;
        values.insert(values.end(), begin, begin + 80 * 3000);
      }
      StorageView features({batch, 80, 3000}, values);
      const auto encode_start = Clock::now();
      auto encoded = model.encode(features, false).get();
      synchronize_device(Device::MPS, 0);
      std::cout << nlohmann::json({{"kind", "encode"}, {"label", label},
          {"precision", precision}, {"batch", batch}, {"seconds", seconds(encode_start)}}).dump() << std::endl;
      for (const size_t beam : {size_t(5), size_t(1)}) {
        if (batch == 1 && beam != 5)
          continue;
        if (full && beam != 5)
          continue;
        for (const bool timestamps : {true, false}) {
          if (full && !timestamps)
            continue;
          const std::vector<size_t> prompt = timestamps ? std::vector<size_t>{50257}
                                                       : std::vector<size_t>{50257, 50362};
          const std::vector<std::vector<size_t>> prompts(batch, prompt);
          models::WhisperOptions options;
          options.beam_size = beam;
          options.max_length = 256;
          options.return_scores = true;
          options.suppress_tokens = {-1};
          for (int iteration = 0; iteration <= samples; ++iteration) {
            const auto start = Clock::now();
            if (full) {
              encoded = model.encode(features, false).get();
              synchronize_device(Device::MPS, 0);
            }
            const auto decoder_start = Clock::now();
            auto futures = model.generate(encoded, prompts, options);
            std::vector<std::vector<size_t>> tokens;
            std::vector<float> scores;
            for (auto& future : futures) {
              const auto result = future.get();
              tokens.push_back(result.sequences_ids.at(0));
              scores.push_back(result.scores.at(0));
            }
            synchronize_device(Device::MPS, 0);
            std::cout << nlohmann::json({{"kind", full ? "request" : "decode"}, {"label", label},
                {"precision", precision}, {"batch", batch}, {"beam", beam},
                {"timestamps", timestamps}, {"cold", iteration == 0},
                {"iteration", iteration}, {"seconds", seconds(start)},
                {"decoder_seconds", seconds(decoder_start)},
                {"tokens", tokens}, {"scores", scores}}).dump() << std::endl;
          }
        }
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
