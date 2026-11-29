CXX ?= g++
CXXFLAGS_BASE = -O3 -std=c++17
CXXFLAGS_V3   = -O3 -march=native -ffast-math -std=c++17 -Wall -Wextra

.PHONY: all v1 v2 v3 test bench bench-3d clean

all: v1 v2 v3

v1: dodec_5d_server_v1
v2: dodec_5d_server_v2
v3: dodec_5d_server_v3

dodec_5d_server_v1: Dodec_5d_geometric_server.cpp
	$(CXX) $(CXXFLAGS_BASE) $< -o $@

dodec_5d_server_v2: Dodec_5d_geometric_server_v2.cpp
	$(CXX) $(CXXFLAGS_BASE) -Wall -Wextra $< -o $@

dodec_5d_server_v3: Dodec_5d_geometric_server_v3.cpp
	$(CXX) $(CXXFLAGS_V3) $< -o $@

test: v3
	python3 hypercortex_memory.py --self-test

bench-3d: v3
	python3 -u benchmark_3d_spherical_dodec.py

bench: all
	python3 -u benchmark_context_memory.py
	python3 -u benchmark_v3_research.py
	python3 -u benchmark_ablations_and_scaling.py
	python3 -u benchmark_3d_spherical_dodec.py

clean:
	rm -f dodec_5d_server_v1 dodec_5d_server_v2 dodec_5d_server_v3
