#pragma once

#include <vector>

// What DebandDetailMask's passes need from the host.

// The widest blur's radius, at a sigma of 12.
constexpr int kMaskMaxRadius = 36;

int mask_blur_radius(double sigma);
// The weights of vsrgtools.gauss_blur, whole numbers for `whole`.
std::vector<double> mask_blur_weights(double sigma, bool whole);

constexpr int kRemoveGrainModes = 28;
// vsrgtools.remove_grain of every 3x3 neighbourhood that a mask can have.
std::vector<double> remove_grain_table(int mode, int bits, bool is_float);
