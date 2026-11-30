#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

struct MullerNearCorrectionEntry {
    int column = -1;
    std::complex<double> k1 = 0.0;
    std::complex<double> k2_epsilon = 0.0;
    std::complex<double> k2_mu = 0.0;
};

struct MullerNearCorrection {
    std::vector<int> row_offsets;
    std::vector<MullerNearCorrectionEntry> entries;

    bool packed() const { return !ids_.empty(); }
    size_t size() const { return packed() ? ids_.size() : entries.size(); }
    size_t unique_coefficients() const { return values_.size(); }
    size_t storage_bytes() const {
        return entries.capacity()*sizeof(MullerNearCorrectionEntry) +
            ids_.capacity()*sizeof(uint16_t) + columns_.capacity()*sizeof(int) +
            values_.capacity()*sizeof(Coefficients);
    }
    MullerNearCorrectionEntry operator[](size_t i) const {
        if (!packed()) return entries[i];
        const auto& values = values_[ids_[i]];
        MullerNearCorrectionEntry result;
        result.column = columns_[i];
        result.k1 = values[0];
        result.k2_epsilon = values[1];
        result.k2_mu = values[2];
        return result;
    }
    int column(size_t i) const { return packed() ? columns_[i] : entries[i].column; }

    // The caller can continue using the original rows if the dictionary does not fit.
    bool pack() {
        if (packed()) return true;
        if (entries.empty()) return false;
        std::unordered_map<Key,uint16_t,Hash> labels;
        std::vector<Coefficients> values;
        std::vector<uint16_t> ids;
        std::vector<int> columns;
        ids.reserve(entries.size());
        columns.reserve(entries.size());
        for (const auto& entry : entries) {
            Coefficients coeff = {{entry.k1,entry.k2_epsilon,entry.k2_mu}};
            Key key;
            static_assert(sizeof(key)==sizeof(coeff),"unexpected complex128 representation");
            std::memcpy(key.data(), coeff.data(), sizeof(key));
            auto it = labels.find(key);
            if (it == labels.end()) {
                if (values.size() > std::numeric_limits<uint16_t>::max()) return false;
                it = labels.emplace(key,static_cast<uint16_t>(values.size())).first;
                values.push_back(coeff);
            }
            ids.push_back(it->second);
            columns.push_back(entry.column);
        }
        if (ids.capacity()*sizeof(uint16_t) + columns.capacity()*sizeof(int) +
            values.capacity()*sizeof(Coefficients) >= entries.capacity()*sizeof(MullerNearCorrectionEntry))
            return false;
        ids_.swap(ids);
        columns_.swap(columns);
        values_.swap(values);
        std::vector<MullerNearCorrectionEntry>().swap(entries);
        return true;
    }

private:
    using Coefficients = std::array<std::complex<double>,3>;
    using Key = std::array<uint64_t,6>;
    struct Hash {
        size_t operator()(const Key& key) const {
            uint64_t h=14695981039346656037ULL;
            for (uint64_t word : key) {
                h ^= word;
                h *= 1099511628211ULL;
                h ^= h >> 32;
            }
            return static_cast<size_t>(h);
        }
    };
    std::vector<int> columns_;
    std::vector<uint16_t> ids_;
    std::vector<Coefficients> values_;
};
