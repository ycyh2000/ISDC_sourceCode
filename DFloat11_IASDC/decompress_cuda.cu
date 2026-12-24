using u8 = unsigned char;
using u32 = unsigned int;
using i64 = long long;

__device__ unsigned read_bits(const u8* data, i64 pos, int width) {
    unsigned value = 0;
    for (int bit = 0; bit < width; ++bit, ++pos)
        value = (value << 1) | ((data[pos / 8] >> (7 - pos % 8)) & 1u);
    return value;
}

extern "C" __global__ void decode(
    const short* tree, const u8* widths, const u8* mantissa,
    const i64* mantissa_offsets, const u8* slots, const u8* signs,
    const u8* payload, const i64* payload_offsets, const u32* bounds,
    const u32* masks, const i64* mask_offsets, int groups, int base, int compact,
    unsigned short* output, int* errors)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const i64 begin = payload_offsets[row];
    const i64 end = payload_offsets[row + 1];
    const int low = compact ? bounds[2ll * row] : (end - begin) / 32;
    const int high = compact ? bounds[2ll * row + 1] : low;
    const i64 mask_base = compact ? mask_offsets[row] : 0;
    i64 tail = begin + 32ll * low;
    int byte_index = 0, left = 0;
    unsigned byte = 0;
    bool valid = true;
    int width_bits = 0;
    for (int n = 7 - base; n; n >>= 1) ++width_bits;
    i64 round_start = mantissa_offsets[row];

    for (int round = 0; round <= (groups - 1) / 32; ++round) {
        const int group = round * 32 + lane;
        const i64 gid = static_cast<i64>(row) * groups + group;
        const bool active = group < groups;
        const int width = active ? base + read_bits(widths, gid * width_bits, width_bits) : 0;
        const int length = active ? 7 + 3 * width : 0;
        int inclusive = length;
        for (int step = 1; step < 32; step <<= 1) {
            int prior = __shfl_up_sync(0xffffffffu, inclusive, step);
            if (lane >= step) inclusive += prior;
        }
        i64 pos = round_start + inclusive - length;
        round_start += __shfl_sync(0xffffffffu, inclusive, 31);
        if (!active || !valid) continue;
        unsigned fraction = read_bits(mantissa, pos, 7);
        pos += 7;

        for (int i = 0; i < 4; ++i) {
            if (i) {
                fraction += read_bits(mantissa, pos, width);
                pos += width;
            }
            int node = 0;
            while (tree[3 * node + 2] < 0) {
                if (!left) {
                    if (byte_index >= high) { valid = false; break; }
                    i64 address;
                    if (byte_index < low) {
                        address = begin + 32ll * byte_index + lane;
                    } else {
                        const u32 mask = masks[mask_base + byte_index - low];
                        if (!(mask & (1u << lane))) { valid = false; break; }
                        address = tail + __popc(mask & ((1u << lane) - 1));
                        tail += __popc(mask);
                    }
                    if (address >= end) { valid = false; break; }
                    byte = payload[address];
                    left = 8;
                    ++byte_index;
                }
                node = tree[3 * node + ((byte >> --left) & 1u)];
                if (node < 0) { valid = false; break; }
            }
            if (!valid) break;
            const i64 index = 4 * gid + i;
            const unsigned slot = slots[index];
            const unsigned sign = read_bits(signs, index, 1);
            if (slot >= 8 || fraction > 127) { valid = false; break; }
            output[8 * gid + slot] = (sign << 15) | (tree[3 * node + 2] << 7) | fraction;
        }
    }
    if (!valid || round_start != mantissa_offsets[row + 1]) atomicExch(errors + row, 1);
}
