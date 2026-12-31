#pragma once

#include "igdc.hpp"
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc {

class SparseBitTable {
public:
    static constexpr uint32_t kUnassigned = std::numeric_limits<uint32_t>::max();

    explicit SparseBitTable(uint32_t initial_capacity = 16)
        : capacity_(initial_capacity < 16 ? 16 : initial_capacity),
          lowest_one_idx_(capacity_),
          physical_bits_(capacity_, 0),
          slot_occupied_(capacity_, 0),
          slot_to_pk_(capacity_, kUnassigned) {}

    void write(uint32_t pk, uint8_t bit_val) {
        bit_val = (bit_val != 0) ? 1 : 0;

        if (pk >= locator_.size()) {
            locator_.resize(static_cast<size_t>(pk) + 1, kUnassigned);
        }

        const uint32_t existing_slot = locator_[pk];
        if (existing_slot != kUnassigned) {
            if (physical_bits_[existing_slot] == bit_val) {
                return;
            }
            slot_occupied_[existing_slot] = 0;
            slot_to_pk_[existing_slot] = kUnassigned;
            if (physical_bits_[existing_slot] == 0) {
                --zero_count_;
            } else {
                --one_count_;
            }
            locator_[pk] = kUnassigned;
        }

        if ((bit_val == 0 && (zero_count_ + 1) > (capacity_ / 2)) ||
            (bit_val == 1 && (one_count_ + 1) > (capacity_ / 2))) {
            double_capacity();
        }

        const uint32_t slot = allocate_sparse_slot(pk, bit_val);
        locator_[pk] = slot;
        physical_bits_[slot] = bit_val;
        slot_occupied_[slot] = 1;
        slot_to_pk_[slot] = pk;

        if (bit_val == 0) {
            ++zero_count_;
        } else {
            ++one_count_;
        }
    }

    inline uint8_t read(uint32_t pk) const {
        if (pk >= locator_.size() || locator_[pk] == kUnassigned) {
            return 0;
        }
        return physical_bits_[locator_[pk]];
    }

    inline uint32_t physical_location(uint32_t pk) const {
        return (pk < locator_.size()) ? locator_[pk] : kUnassigned;
    }

    // Export this 1-bit table directly into a lossless IGDC archive
    std::vector<uint8_t> export_table_igdc() const {
        const uint32_t num_pks = static_cast<uint32_t>(locator_.size());
        const size_t packed_bytes = (static_cast<size_t>(num_pks) + 7) / 8;

        std::vector<uint8_t> raw(sizeof(uint32_t) + packed_bytes, 0);
        std::memcpy(raw.data(), &num_pks, sizeof(uint32_t));

        for (uint32_t pk = 0; pk < num_pks; ++pk) {
            if (read(pk) != 0) {
                raw[sizeof(uint32_t) + (pk >> 3)] |= static_cast<uint8_t>(1U << (pk & 7U));
            }
        }
        return igdc::compress(raw, StreamType::Database);
    }

    // Reconstruct a SparseBitTable directly from an IGDC archive
    static SparseBitTable import_table_igdc(std::span<const uint8_t> archive) {
        std::vector<uint8_t> raw = igdc::decompress(archive);
        if (raw.size() < sizeof(uint32_t)) {
            throw std::runtime_error("Invalid SparseBitTable IGDC payload");
        }

        uint32_t num_pks = 0;
        std::memcpy(&num_pks, raw.data(), sizeof(uint32_t));

        if (raw.size() - sizeof(uint32_t) < (static_cast<size_t>(num_pks) + 7) / 8) {
            throw std::runtime_error("Invalid SparseBitTable IGDC payload");
        }
        SparseBitTable table(16);
        for (uint32_t pk = 0; pk < num_pks; ++pk) {
            const uint8_t bit = (raw[sizeof(uint32_t) + (pk >> 3)] >> (pk & 7U)) & 1U;
            table.write(pk, bit);
        }
        return table;
    }

    uint32_t capacity() const { return capacity_; }
    uint32_t zero_count() const { return zero_count_; }
    uint32_t one_count() const { return one_count_; }
    uint32_t lowest_one_index() const { return lowest_one_idx_; }
    size_t logical_size() const { return locator_.size(); }
    const std::vector<uint8_t>& physical_storage() const { return physical_bits_; }

private:
    uint32_t capacity_ = 16;
    uint32_t zero_count_ = 0;
    uint32_t one_count_ = 0;
    uint32_t lowest_one_idx_ = 16;

    std::vector<uint32_t> locator_;
    std::vector<uint8_t>  physical_bits_;
    std::vector<uint8_t>  slot_occupied_;
    std::vector<uint32_t> slot_to_pk_;

    uint32_t allocate_sparse_slot(uint32_t pk, uint8_t bit_val) {
        const uint32_t half = capacity_ / 2;
        const uint32_t zone_start = (bit_val == 0) ? 0 : half;
        const uint32_t mask = half - 1;

        uint32_t offset = (pk * 2654435761U) & mask;
        while (slot_occupied_[zone_start + offset]) {
            offset = (offset + 1) & mask;
        }
        const uint32_t chosen = zone_start + offset;
        if (bit_val == 1 && chosen < lowest_one_idx_) {
            lowest_one_idx_ = chosen;
        }
        return chosen;
    }

    void double_capacity() {
        const uint32_t old_cap = capacity_;
        const uint32_t new_cap = old_cap * 2;

        std::vector<uint8_t> old_bits = std::move(physical_bits_);

        capacity_ = new_cap;
        lowest_one_idx_ = new_cap;
        physical_bits_.assign(new_cap, 0);
        slot_occupied_.assign(new_cap, 0);
        slot_to_pk_.assign(new_cap, kUnassigned);

        for (uint32_t pk = 0; pk < locator_.size(); ++pk) {
            const uint32_t old_slot = locator_[pk];
            if (old_slot == kUnassigned) continue;

            const uint8_t val = old_bits[old_slot];
            const uint32_t new_slot = allocate_sparse_slot(pk, val);
            locator_[pk] = new_slot;
            physical_bits_[new_slot] = val;
            slot_occupied_[new_slot] = 1;
            slot_to_pk_[new_slot] = pk;
        }
    }
};

} // namespace igdc
