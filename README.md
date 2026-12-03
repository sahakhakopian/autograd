# autograd

A reverse-mode autodiff engine written from scratch in C++ 20 with a small neural network library built on top of it.
Some features include: dynamic computation graphs, strided N-D tensors, linear algebra primitives, neural network layers, gradient optimizers, and pooled intrusive-refcounted memory management.

### Building & Running Tests

```bash
# Build library, tests, and example
make

# Run all unit and finite-difference gradcheck tests
make test

# Build and run with AddressSanitizer + UndefinedBehaviorSanitizer
make test-san

# Run the MNIST training example (expects IDX files in data/mnist)
./build/train_mnist --data-dir data/mnist
```

### Example usage

```cpp
#include "autograd/autograd_all.hpp"

int main() {
    using namespace autograd;
    auto x = Tensor::randn({4, 3}, 0.0, 1.0, true);
    Linear layer(3, 2);
    auto loss = mse_loss(gelu(layer(x)), Tensor::zeros({4, 2}));
    loss.backward();
}
```

### License

MIT