#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "autograd/autograd_all.hpp"

using namespace autograd;

namespace {

struct MnistDataset {
    std::vector<Scalar> images;
    std::vector<std::size_t> labels;
    std::size_t num_samples = 0;
};

std::uint32_t read_be_u32(std::ifstream& ifs) {
    unsigned char bytes[4];
    ifs.read(reinterpret_cast<char*>(bytes), 4);
    if (!ifs) {
        throw std::runtime_error("Unexpected EOF while reading IDX header");
    }
    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) |
           static_cast<std::uint32_t>(bytes[3]);
}

MnistDataset load_idx_dataset(const std::filesystem::path& images_path,
                              const std::filesystem::path& labels_path,
                              std::size_t max_samples = 0) {
    std::ifstream img_file(images_path, std::ios::binary);
    std::ifstream lbl_file(labels_path, std::ios::binary);
    if (!img_file || !lbl_file) {
        throw std::runtime_error("Could not open MNIST IDX files: " + images_path.string() +
                                 " and " + labels_path.string());
    }

    std::uint32_t img_magic = read_be_u32(img_file);
    std::uint32_t num_images = read_be_u32(img_file);
    std::uint32_t rows = read_be_u32(img_file);
    std::uint32_t cols = read_be_u32(img_file);

    std::uint32_t lbl_magic = read_be_u32(lbl_file);
    std::uint32_t num_labels = read_be_u32(lbl_file);

    if (img_magic != 2051 || lbl_magic != 2049) {
        throw std::runtime_error("Invalid MNIST IDX magic numbers");
    }
    if (num_images != num_labels || rows != 28 || cols != 28) {
        throw std::runtime_error("Unexpected MNIST IDX dimensions");
    }

    std::size_t count = num_images;
    if (max_samples > 0 && max_samples < count) {
        count = max_samples;
    }

    MnistDataset ds;
    ds.num_samples = count;
    ds.images.resize(count * 784);
    ds.labels.resize(count);

    std::vector<unsigned char> raw_pixels(count * 784);
    std::vector<unsigned char> raw_labels(count);
    img_file.read(reinterpret_cast<char*>(raw_pixels.data()),
                  static_cast<std::streamsize>(raw_pixels.size()));
    lbl_file.read(reinterpret_cast<char*>(raw_labels.data()),
                  static_cast<std::streamsize>(raw_labels.size()));
    if (!img_file || !lbl_file) {
        throw std::runtime_error("Unexpected EOF while reading MNIST IDX payload");
    }

    for (std::size_t i = 0; i < raw_pixels.size(); ++i) {
        ds.images[i] = static_cast<Scalar>(raw_pixels[i]) / 255.0;
    }
    for (std::size_t i = 0; i < count; ++i) {
        ds.labels[i] = static_cast<std::size_t>(raw_labels[i]);
    }
    return ds;
}

std::pair<Tensor, std::vector<std::size_t>> gather_batch(const MnistDataset& ds,
                                                         const std::vector<std::size_t>& order,
                                                         std::size_t start,
                                                         std::size_t batch_size) {
    std::size_t end = std::min(start + batch_size, ds.num_samples);
    std::size_t b = end - start;
    std::vector<Scalar> bx(b * 784);
    std::vector<std::size_t> by(b);
    for (std::size_t i = 0; i < b; ++i) {
        std::size_t idx = order[start + i];
        const Scalar* src = ds.images.data() + idx * 784;
        std::copy(src, src + 784, bx.data() + i * 784);
        by[i] = ds.labels[idx];
    }
    return {Tensor::from_data(bx, {b, 784}, false), std::move(by)};
}

double evaluate_accuracy(const Sequential& model,
                         const MnistDataset& ds,
                         std::size_t batch_size) {
    NoGradGuard ng;
    std::vector<std::size_t> order(ds.num_samples);
    std::iota(order.begin(), order.end(), 0);

    std::size_t correct = 0;
    for (std::size_t start = 0; start < ds.num_samples; start += batch_size) {
        auto [bx, by] = gather_batch(ds, order, start, batch_size);
        Tensor logits = model(bx);
        std::size_t b = by.size();
        for (std::size_t i = 0; i < b; ++i) {
            std::size_t best_c = 0;
            Scalar best_v = logits.at({i, 0});
            for (std::size_t c = 1; c < 10; ++c) {
                Scalar v = logits.at({i, c});
                if (v > best_v) {
                    best_v = v;
                    best_c = c;
                }
            }
            if (best_c == by[i]) {
                ++correct;
            }
        }
    }
    return static_cast<double>(correct) / static_cast<double>(ds.num_samples);
}

}

int main(int argc, char** argv) {
    std::filesystem::path data_dir = "data/mnist";
    int epochs = 5;
    std::size_t batch_size = 64;
    std::size_t max_train = 0;
    std::size_t max_test = 0;
    Scalar lr = 3e-3;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data-dir" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--epochs" && i + 1 < argc) {
            epochs = std::stoi(argv[++i]);
        } else if (arg == "--batch-size" && i + 1 < argc) {
            batch_size = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (arg == "--max-train" && i + 1 < argc) {
            max_train = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (arg == "--max-test" && i + 1 < argc) {
            max_test = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (arg == "--lr" && i + 1 < argc) {
            lr = std::stod(argv[++i]);
        }
    }

    auto train_img = data_dir / "train-images-idx3-ubyte";
    auto train_lbl = data_dir / "train-labels-idx1-ubyte";
    auto test_img = data_dir / "t10k-images-idx3-ubyte";
    auto test_lbl = data_dir / "t10k-labels-idx1-ubyte";

    for (const auto& p : {train_img, train_lbl, test_img, test_lbl}) {
        if (!std::filesystem::exists(p)) {
            std::cerr << "Missing required MNIST IDX file: " << p << "\n"
                      << "Place train-images-idx3-ubyte, train-labels-idx1-ubyte, "
                      << "t10k-images-idx3-ubyte, and t10k-labels-idx1-ubyte in "
                      << data_dir << " (or pass --data-dir <path>).\n";
            return 1;
        }
    }

    manual_seed(2026);
    MemoryPool::instance().trim();
    MemoryPool::instance().reset_stats();

    {
        std::cout << "Loading MNIST IDX dataset from " << data_dir << "\n";
        MnistDataset train_ds = load_idx_dataset(train_img, train_lbl, max_train);
        MnistDataset test_ds = load_idx_dataset(test_img, test_lbl, max_test);

        Sequential model;
        model.add(std::make_shared<Linear>(784, 128));
        model.add(std::make_shared<GELU>());
        model.add(std::make_shared<Linear>(128, 64));
        model.add(std::make_shared<GELU>());
        model.add(std::make_shared<Linear>(64, 10));

        AdamW optimizer(model.parameters(), lr, 0.9, 0.999, 1e-8, 1e-4);

        std::vector<std::size_t> order(train_ds.num_samples);
        std::iota(order.begin(), order.end(), 0);

        for (int epoch = 1; epoch <= epochs; ++epoch) {
            std::shuffle(order.begin(), order.end(), default_rng());
            Scalar epoch_loss = 0.0;
            std::size_t num_batches = 0;

            for (std::size_t start = 0; start < train_ds.num_samples; start += batch_size) {
                auto [bx, by] = gather_batch(train_ds, order, start, batch_size);
                optimizer.zero_grad();
                Tensor logits = model(bx);
                Tensor loss = cross_entropy_loss(logits, by);
                epoch_loss += loss.item();
                ++num_batches;
                loss.backward();
                clip_grad_norm(model.parameters(), 5.0);
                optimizer.step();
            }

            Scalar avg_loss = epoch_loss / static_cast<Scalar>(num_batches);
            double train_acc = evaluate_accuracy(model, train_ds, batch_size);
            double test_acc = evaluate_accuracy(model, test_ds, batch_size);
            std::cout << "Epoch " << std::setw(2) << epoch << "/" << epochs
                      << " | loss=" << std::fixed << std::setprecision(4) << avg_loss
                      << " | train_acc=" << std::setprecision(1) << (train_acc * 100.0) << "%"
                      << " | test_acc=" << (test_acc * 100.0) << "%\n";
        }
    }

    PoolStats stats = MemoryPool::instance().stats();
    std::cout << "\nMemoryPool stats after training scope cleanup:\n"
              << "  total_allocations  = " << stats.total_allocations << "\n"
              << "  pool_hits          = " << stats.pool_hits << "\n"
              << "  pool_misses        = " << stats.pool_misses << "\n"
              << "  hit_rate           = " << std::fixed << std::setprecision(2)
              << (stats.hit_rate() * 100.0) << "%\n"
              << "  peak_active_bytes  = " << stats.peak_active_bytes << "\n"
              << "  cached_bytes       = " << stats.cached_bytes << "\n"
              << "  active_allocations = " << stats.active_allocations << "\n";

    return (stats.active_allocations == 0) ? 0 : 1;
}
