CXX := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Iinclude

SRCS := $(wildcard src/*.cpp)
OBJS := $(patsubst src/%.cpp,build/obj/%.o,$(SRCS))
LIB := build/libautograd.a

.PHONY: all clean

all: $(LIB)

build/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

clean:
	rm -rf build
