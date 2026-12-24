// A row or column of the frame, mirrored with the edge sample repeated.
int mirror(int i, int n) {
    return clamp(i < 0 ? -1 - i : i >= n ? 2 * n - 1 - i : i, 0, n - 1);
}
