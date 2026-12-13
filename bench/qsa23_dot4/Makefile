SRC ?= ../../src/kernels/cuda/qsa_select.cu
FLAGS = -O3 -std=c++17 --offload-arch=gfx906
all: dot4 isa
fp.inc: $(SRC) Makefile
	echo 'df5ef07d350b64e209fe7275448d3d475779451460c8459b97d0ec3a444a0a35  $(SRC)' | sha256sum -c -
	sed -n '33,60p;470,494p;508,573p;1608,1682p' $< > $@
dot4: dot4.hip fp.inc
	hipcc $(FLAGS) $< -o $@
dot4.s: dot4.hip fp.inc
	hipcc $(FLAGS) --cuda-device-only -S $< -o $@
isa: dot4.s
	awk '/^\.amdgpu_hsa_kernel|^[^ \t.].*:@? .*@/ {print $$1} /v_dot4_i32_i8/ {dot++} /\.amdhsa_kernel / {print $$2, "static DOT4", dot+0; dot=0} /\.amdhsa_(private_segment_fixed_size|next_free_vgpr|group_segment_fixed_size)|Spilled/ {print}' $<
	grep -E 'spill_count|private_segment_fixed_size:' $<
	grep -q v_dot4_i32_i8 $<
.PHONY: all isa
