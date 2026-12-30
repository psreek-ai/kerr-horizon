CXX      := g++
CXXFLAGS := -O3 -std=c++17 -fopenmp -march=native -Wall -Wextra
LDFLAGS  := -lm
TARGET   := kerr_raytracer

.PHONY: all verify run png clean

all: $(TARGET)

$(TARGET): kerr_raytracer.cpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) kerr_raytracer.cpp $(LDFLAGS)

verify: $(TARGET)
	./$(TARGET) --verify

run: $(TARGET)
	./$(TARGET)

png: run
	mkdir -p assets
	ffmpeg -y -loglevel error -i kerr_a0998.ppm assets/kerr_shadow.png
	ffmpeg -y -loglevel error -i spin_comparison.ppm assets/spin_comparison.png

clean:
	rm -f $(TARGET) *.o *.ppm
