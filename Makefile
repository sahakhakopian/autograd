CXX := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wpedantic -MMD -MP -Iinclude
SAN_FLAGS := -std=c++20 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -MMD -MP -Iinclude

SRCS := $(wildcard src/*.cpp)
OBJS := $(patsubst src/%.cpp,build/obj/%.o,$(SRCS))
SAN_OBJS := $(patsubst src/%.cpp,build_san/obj/%.o,$(SRCS))

TEST_SRCS := $(wildcard tests/test_*.cpp)
TEST_BINS := $(patsubst tests/%.cpp,build/tests/%,$(TEST_SRCS))
SAN_TEST_BINS := $(patsubst tests/%.cpp,build_san/tests/%,$(TEST_SRCS))

LIB := build/libautograd.a
SAN_LIB := build_san/libautograd.a
EXAMPLE_BIN := build/train_mnist
SAN_EXAMPLE_BIN := build_san/train_mnist

DEPS := $(OBJS:.o=.d) $(SAN_OBJS:.o=.d) \
        $(addsuffix .d,$(TEST_BINS)) $(addsuffix .d,$(SAN_TEST_BINS)) \
        $(EXAMPLE_BIN).d $(SAN_EXAMPLE_BIN).d

.PHONY: all test test-san example clean

all: $(LIB) $(TEST_BINS) $(EXAMPLE_BIN)

example: $(EXAMPLE_BIN)

build/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

build/tests/%: tests/%.cpp $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(LIB) -o $@

$(EXAMPLE_BIN): examples/train_mnist.cpp $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(LIB) -o $@

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do \
		echo "=== Running $$t ==="; \
		./$$t || exit 1; \
	done

build_san/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_FLAGS) -c $< -o $@

$(SAN_LIB): $(SAN_OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

build_san/tests/%: tests/%.cpp $(SAN_LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_FLAGS) $< $(SAN_LIB) -o $@

$(SAN_EXAMPLE_BIN): examples/train_mnist.cpp $(SAN_LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_FLAGS) $< $(SAN_LIB) -o $@

test-san: $(SAN_TEST_BINS) $(SAN_EXAMPLE_BIN)
	@for t in $(SAN_TEST_BINS); do \
		echo "=== Running $$t (ASan+UBSan) ==="; \
		./$$t || exit 1; \
	done

clean:
	rm -rf build build_san

-include $(DEPS)
