// Whether x * x + y * y reaches EDGE as EdgeMasks computes it: only x * x and the sum
// are rounded. `lost` is what the rounding takes from y * y. An fma would do, but RADV
// makes a product and a sum of it. A sum rounds up to EDGE from halfway between it and
// the float before it, and halfway itself goes to the even one. Close to EDGE, where it
// matters, all differences are exact.
bvec2 marked(vec2 x, vec2 y) {
    const uint edge = floatBitsToUint(EDGE);
    const float half_step = (EDGE - uintBitsToFloat(edge - 1u)) * 0.5;
    const vec2 high = uintBitsToFloat(floatBitsToUint(y) & 0xFFFFF000u);
    precise const vec2 low = y - high;
    precise const vec2 xx = x * x, yy = y * y;
    precise const vec2 lost = high * high - yy + 2.0 * (high * low) + low * low;
    const vec2 most = max(xx, yy), least = min(xx, yy);
    const vec2 part = mix(vec2(EDGE * 0.5), vec2(EDGE), greaterThanEqual(most, vec2(EDGE * 0.5)));
    precise const vec2 over = most - part + (least - (EDGE - part)) + half_step;
    return (edge & 1u) == 0 ? greaterThanEqual(over, -lost) : greaterThan(over, -lost);
}
