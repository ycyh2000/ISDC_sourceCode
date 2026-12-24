using Byte = unsigned char;
using Word = unsigned short;
using BitOffset = long long;
static_assert(sizeof(Byte) == 1 && sizeof(Word) == 2 && sizeof(BitOffset) == 8,
              "Unexpected IASDC storage type sizes");

namespace {
constexpr int kLanes = 32;
constexpr unsigned kWarpMask = 0xffffffffu;
// A warp can consume at most 96 width bits or 896 mantissa bits per tile.
constexpr int kWidthWords = 32;
constexpr int kMantissaWords = 64;

struct RingCursor {
    BitOffset read_bit;
    BitOffset write_word;
    BitOffset end_bit;
};

template<int Capacity>
__device__ void refill(const Byte* stream, unsigned (&ring)[Capacity],
                       RingCursor& cursor, unsigned required_bits, int lane) {
    if (!required_bits) return;
    const BitOffset needed_end = (cursor.read_bit + required_bits + 31) >> 5;
    if (needed_end <= cursor.write_word) return;

    // The partially consumed head word remains occupied until all its bits are read.
    const BitOffset read_word = cursor.read_bit >> 5;
    const int free_words = Capacity - int(cursor.write_word - read_word);
    const BitOffset end_word = (cursor.end_bit + 31) >> 5;
    const BitOffset remaining = end_word - cursor.write_word;
    int count = free_words < kLanes ? free_words : kLanes;
    if (remaining < count) count = int(remaining);

    if (lane < count) {
        const BitOffset word = cursor.write_word + lane;
        const BitOffset first_byte = word << 2;
        const BitOffset end_byte = (cursor.end_bit + 7) >> 3;
        unsigned value = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const BitOffset byte = first_byte + j;
            value <<= 8;
            if (byte < end_byte) value |= stream[byte];
        }
        ring[word & (Capacity - 1)] = value;
    }
    __syncwarp(kWarpMask);
    cursor.write_word += count;
}

template<int Capacity>
__device__ unsigned read_bits(const unsigned (&ring)[Capacity],
                              BitOffset offset, unsigned width) {
    if (!width) return 0;
    const BitOffset word = offset >> 5;
    const unsigned bit = offset & 31;
    unsigned value = ring[word & (Capacity - 1)] << bit;
    if (bit + width > 32) {
        value |= ring[(word + 1) & (Capacity - 1)] >> (32 - bit);
    }
    return value >> (32 - width);
}
}  // namespace

extern "C" __global__ void decode_iasdc(
    const Byte* widths, const Byte* mantissa, const BitOffset* row_bits,
    const Byte* slots, const Byte* signs, const Byte* exponents,
    int groups, int base, int width_bits, Word* output
) {
    __shared__ unsigned width_ring[kWidthWords];
    __shared__ unsigned mantissa_ring[kMantissaWords];

    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const BitOffset row_group = BitOffset(row) * groups;
    const BitOffset width_start = row_group * width_bits;
    const BitOffset mantissa_start = row_bits[row];
    RingCursor width_cursor{width_start, width_start >> 5,
                            width_start + BitOffset(groups) * width_bits};
    RingCursor mantissa_cursor{mantissa_start, mantissa_start >> 5, row_bits[row + 1]};

    for (int tile = 0; tile < groups; tile += kLanes) {
        const int remaining = groups - tile;
        const int active_groups = remaining < kLanes ? remaining : kLanes;
        const unsigned width_length = active_groups * width_bits;
        refill(widths, width_ring, width_cursor, width_length, lane);

        unsigned width = 0;
        unsigned length = 0;
        if (lane < active_groups) {
            width = base + read_bits(width_ring, width_cursor.read_bit + lane * width_bits,
                                     width_bits);
            length = 7 + 3 * width;
        }

        unsigned inclusive = length;
        #pragma unroll
        for (int step = 1; step < kLanes; step *= 2) {
            const unsigned preceding = __shfl_up_sync(kWarpMask, inclusive, step);
            if (lane >= step) inclusive += preceding;
        }
        const unsigned tile_length = __shfl_sync(kWarpMask, inclusive, kLanes - 1);
        if (__any_sync(kWarpMask, width > 7)
            || mantissa_cursor.read_bit + tile_length > mantissa_cursor.end_bit) return;

        refill(mantissa, mantissa_ring, mantissa_cursor, tile_length, lane);

        if (lane < active_groups) {
            BitOffset start = mantissa_cursor.read_bit + inclusive - length;
            unsigned value = read_bits(mantissa_ring, start, 7);
            start += 7;
            const BitOffset global_group = row_group + tile + lane;
            for (int i = 0; i < 4; ++i) {
                if (i) {
                    value += read_bits(mantissa_ring, start, width);
                    start += width;
                }
                const BitOffset index = 4 * global_group + i;
                const unsigned sign = (signs[index >> 3] >> (7 - (index & 7))) & 1;
                output[8 * global_group + slots[index]] =
                    Word((sign << 15) | (unsigned(exponents[index]) << 7) | value);
            }
        }

        // Protect both rings from the following tile's cooperative writes.
        __syncwarp(kWarpMask);
        width_cursor.read_bit += width_length;
        mantissa_cursor.read_bit += tile_length;
    }
}
