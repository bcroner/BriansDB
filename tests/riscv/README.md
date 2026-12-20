# Live mode on BriansRISCV

`live_bench.c` runs the live-mode kernel (`include/live_kernel.h`) bare-metal
on the 4-hart BriansRISCV cluster (rv64im). Each hart codes one 16-row stripe
of a 128x64 luma crop of the 4K60 test clip (`live_data.h`): frame 0 with
spatial prediction, frame 1 with temporal prediction, decodes both and
checks them. It prints cycles (`mcycle`) and instructions (`minstret`) per
sample for each phase.

From a BriansRISCV checkout, after `make build`:

    riscv64-unknown-elf-gcc -march=rv64im_zicsr_zifencei -mabi=lp64 -mcmodel=medany -static \
      -nostdlib -nostartfiles -O2 -ffreestanding -Wl,--no-warn-rwx-segments \
      -Isw -I<BriansDB>/include -I<BriansDB>/tests/riscv -T sw/link.ld sw/crt0.S \
      <BriansDB>/tests/riscv/live_bench.c -o live_bench.elf
    obj_dir/Vriscv_quad_cluster +elf=live_bench.elf +maxcycles=50000000
