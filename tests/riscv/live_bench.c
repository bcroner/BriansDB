// IGDC live-mode kernel on the BriansRISCV cluster: each of the 4 harts
// codes one 16-row stripe of a 128x64 luma crop of the 4K60 test clip,
// frame 0 (spatial prediction) and frame 1 (temporal), decodes it again and
// checks it. Cycles (mcycle) and instructions (minstret) per phase per hart.
#include "brv.h"
#include "live_kernel.h"
#include "live_data.h"

void* memset(void* d, int c, unsigned long n) { uint8_t* p = d; while (n--) *p++ = (uint8_t)c; return d; }
void* memcpy(void* d, const void* s, unsigned long n) { uint8_t* p = d; const uint8_t* q = s; while (n--) *p++ = *q++; return d; }

#define STRIPE_BYTES (LW * 16 * 4 + LW / 16 + 16)
static uint8_t outb[NUM_HARTS][2][STRIPE_BYTES];
static uint8_t dec0[LW * LH], dec1[LW * LH];
static volatile uint64_t cyc[NUM_HARTS][4], ins[NUM_HARTS][4], len[NUM_HARTS][2], ok[NUM_HARTS], done[NUM_HARTS];

int main(uint64_t hart) {
    const uint32_t y0 = (uint32_t)hart * 16, y1 = y0 + 16;
    uint8_t modes[LW / 16 + 1];
    uint64_t c0, i0;
#define T0() do { c0 = CSRR(mcycle); i0 = CSRR(minstret); } while (0)
#define T1(k) do { cyc[hart][k] = CSRR(mcycle) - c0; ins[hart][k] = CSRR(minstret) - i0; } while (0)
    T0(); len[hart][0] = live_encode_stripe(lf0, 0, LW, y0, y1, outb[hart][0], modes); T1(0);
    T0(); live_decode_stripe(outb[hart][0], len[hart][0], dec0, 0, LW, y0, y1, modes); T1(1);
    T0(); len[hart][1] = live_encode_stripe(lf1, lf0, LW, y0, y1, outb[hart][1], modes); T1(2);
    T0(); live_decode_stripe(outb[hart][1], len[hart][1], dec1, dec0, LW, y0, y1, modes); T1(3);
    uint32_t good = 1;
    for (uint32_t i = y0 * LW; i < y1 * LW; ++i) good &= dec0[i] == lf0[i] && dec1[i] == lf1[i];
    ok[hart] = good;
    done[hart] = 1;
    if (hart != 0) for (;;) {}
    for (int h = 1; h < NUM_HARTS; ++h) while (!done[h]) {}
    static const char* name[4] = {"encode frame 0", "decode frame 0", "encode frame 1", "decode frame 1"};
    const uint64_t samples = 16 * LW;
    for (int k = 0; k < 4; ++k) {
        uint64_t cmax = 0, isum = 0, csum = 0;
        for (int h = 0; h < NUM_HARTS; ++h) { if (cyc[h][k] > cmax) cmax = cyc[h][k]; isum += ins[h][k]; csum += cyc[h][k]; }
        puts_(name[k]); puts_(": cycles/sample x100 "); putu(csum * 100 / (samples * NUM_HARTS));
        puts_("  instructions/sample x100 "); putu(isum * 100 / (samples * NUM_HARTS));
        puts_("  IPC x100 "); putu(isum * 100 / csum);
        puts_("  slowest hart cycles "); putu(cmax); puts_("\n");
    }
    uint64_t b0 = 0, b1 = 0, all = 1;
    for (int h = 0; h < NUM_HARTS; ++h) { b0 += len[h][0]; b1 += len[h][1]; all &= ok[h]; }
    puts_("bytes: frame 0 "); putu(b0); puts_(", frame 1 "); putu(b1); puts_(" of "); putu(LW * LH); puts_(" each; lossless "); puts_(all ? "yes\n" : "NO\n");
    if (!all) fail(1);
    pass();
}
