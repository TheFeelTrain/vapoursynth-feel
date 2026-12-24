// What BasedAA's own passes get. The bases count in elements of their buffer.
layout(push_constant) uniform PC {
    int src_stride;
    int dst_stride;
    int raw_stride;    // NNEDI3's picture
    int mask_stride;
    int big_base;      // the 2x picture
    int turned_base;   // the same turned, with the vertical pass in it
    int out_base;      // turned: what the horizontal pass changed
    int mask_base;
    int search_v;      // words of 32 columns: where EEDI3 searches
    int search_h;
    int found_v;       // and where it changed something
    int found_h;
    float edge;        // the least square of a gradient that counts as an edge
    int near_above;    // sixteenths that a pixel itself has in the enlarged mask, in the
    int near_below;    // upper and in the lower of its rows; a neighbour has the rest
} pc;
