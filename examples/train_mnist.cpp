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

int main() {
    return 0;
}
