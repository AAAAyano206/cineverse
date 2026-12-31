#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr float pi = 3.14159265359f;

struct RGB {
    float r, g, b;
    RGB operator+(RGB c) const { return {r + c.r, g + c.g, b + c.b}; }
    RGB operator*(float s) const { return {r * s, g * s, b * s}; }
};
struct Pixel {
    uint8_t r, g, b, a;
};

float sat(float x) { return std::clamp(x, 0.0f, 1.0f); }
float mix(float a, float b, float k) { return a + (b - a) * k; }
RGB mix(RGB a, RGB b, float k) { return a * (1.0f - k) + b * k; }
float smooth(float a, float b, float x) {
    const float t = sat((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

uint32_t hash(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}
float random(int x, int y = 0) {
    const uint32_t key = uint32_t(x) * 0x9e3779b9u + uint32_t(y) * 0x85ebca6bu;
    return float(hash(key) >> 8) * (1.0f / 16777216.0f);
}
float noise(float x, float y) {
    const int ix = int(std::floor(x)), iy = int(std::floor(y));
    const float u = x - ix, v = y - iy;
    const float a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v);
    return mix(mix(random(ix, iy), random(ix + 1, iy), a),
               mix(random(ix, iy + 1), random(ix + 1, iy + 1), a), b);
}
float fractal(float x, float y, int octaves) {
    float value = 0, gain = 0.51f;
    for (int k = 0; k < octaves; ++k) {
        value += gain * noise(x, y);
        const float u = 1.84f * x - 0.91f * y + 13.7f;
        y = 0.91f * x + 1.84f * y - 8.3f;
        x = u;
        gain *= 0.5f;
    }
    return value;
}

uint8_t byte(float v) { return uint8_t(sat(v) * 255 + 0.5f); }
Pixel pack(RGB c, float alpha = 1) { return {byte(c.r), byte(c.g), byte(c.b), byte(alpha)}; }
RGB unpack(Pixel p) {
    return {p.r / 255.0f, p.g / 255.0f, p.b / 255.0f};
}

class Sky {
    static constexpr int width = 1536, height = 288;
    static constexpr float max_slope = 0.92f;
    std::vector<RGB> map;

public:
    Sky() : map(width * height) {
        for (int j = 0; j < height; ++j) {
            const float el = max_slope * j / (height - 1);
            for (int i = 0; i < width; ++i) {
                const float az = -pi + 2 * pi * i / width;
                map[j * width + i] = make(std::sin(az), -std::cos(az), el);
            }
        }
    }

    static RGB make(float dx, float dy, float elevation) {
        const float lit = smooth(0.33f, 0.998f, -0.67f * dx - 0.742f * dy);
        const float aerial = std::exp(-elevation * 8.8f);
        const RGB clear = mix({0.50f, 0.60f, 0.69f}, {0.73f, 0.747f, 0.730f}, aerial);
        const float distance = 0.78f / (elevation + 0.14f);
        const float x = distance * dx * 2.7f + 27.9f;
        const float y = distance * dy * 1.57f + 18.8f;
        const float displacement = noise(x * 0.76f + 32, y * 0.89f - 14);
        const float u = x + displacement * 0.69f;
        const float v = y + noise(x * 0.61f - 17, y * 0.73f + 24) * 0.54f;
        const float cover = fractal(u, v, 7);
        const float rear = fractal(x * 0.61f + 17, y * 0.53f + 21, 5);
        const float lower = fractal(x * 0.73f + 56, y * 0.61f - 32, 6);
        const float rim = smooth(0.56f, 0.30f, cover);
        const float thickness = smooth(0.33f, 0.68f, cover);
        const float shadow = smooth(0.38f, 0.66f, lower);
        const float cloud = smooth(0.27f, 0.52f, cover);
        const float veil = smooth(0.28f, 0.62f, rear);
        const float opening = lit * (1 - shadow * 0.49f)
                            * std::exp(-std::pow((elevation - 0.065f) / 0.118f, 2));
        const RGB clearing = mix(clear, {0.985f, 0.895f, 0.719f}, 0.78f * opening);
        const RGB haze = mix(clearing, {0.69f, 0.70f, 0.70f}, veil * 0.30f);
        const RGB reflected_light{0.668f, 0.690f, 0.711f};
        const RGB shadow_colour{0.247f, 0.304f, 0.398f};
        RGB bank = mix(reflected_light, shadow_colour, thickness * 0.89f + shadow * 0.11f);
        bank = bank + RGB{0.16f, 0.122f, 0.067f} * (rim * opening);
        const RGB under_cloud = mix(haze, bank, cloud * (1 - 0.38f * aerial));
        const RGB horizon = mix({0.67f, 0.702f, 0.716f}, {0.79f, 0.755f, 0.69f}, lit * 0.56f);
        return mix(under_cloud, horizon, 0.39f * std::exp(-33.0f * elevation));
    }

    RGB sample(float dx, float dy, float z) const {
        const float x = (std::atan2(dx, -dy) + pi) * (width / (2 * pi));
        const float horizontal = std::sqrt(dx * dx + dy * dy);
        const float y = std::clamp(z / std::max(0.0001f, horizontal) / max_slope, 0.0f, 1.0f)
                      * (height - 1.001f);
        const int ix = int(x), iy = int(y);
        const RGB* row = &map[iy * width];
        const int a = ix % width, b = (a + 1) % width;
        return mix(mix(row[a], row[b], x - ix),
                   mix(row[width + a], row[width + b], x - ix), y - iy);
    }
};

struct Layer {
    float y, left, sx, sz;
    int width, height;
    std::vector<Pixel> pixels;

    Layer(float y, float left, float right, float top, float sx, float sz)
        : y(y), left(left), sx(sx), sz(sz), width(int((right - left) / sx) + 2),
          height(int(top / sz) + 2), pixels(width * height) {}

    float x_at(int i) const { return left + i * sx; }
    void over(int i, int j, RGB c, float alpha) {
        Pixel& p = pixels[j * width + i];
        const float a = p.a * (1 - alpha) / 255;
        const float total = alpha + a;
        if (total > 0) p = pack(mix(unpack(p), c, alpha / total), total);
    }

    Pixel sample(float x, float z) const {
        const float u = (x - left) / sx;
        const float v = z / sz;
        if (u < 0 || v < 0 || u >= width - 1 || v >= height - 1) return {};
        const int i = int(u), j = int(v);
        const Pixel* row = &pixels[j * width + i];
        const float tx = u - i, ty = v - j;
        const Pixel subset[] = {row[0], row[1], row[width], row[width + 1]};
        const float weights[] = {(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty};
        float alpha = 0;
        RGB colour{0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            const float a = weights[k] * subset[k].a / 255.0f;
            alpha += a;
            colour = colour + unpack(subset[k]) * a;
        }
        return alpha > .001f ? pack(colour * (1 / alpha), alpha) : Pixel{};
    }
};

Layer ridge(float y, float base, float amplitude, int seed, RGB tree, RGB air) {
    const float distance = -y;
    const float extent = 2.9f * distance + 250;
    Layer layer(y, -extent, extent, base + amplitude * 1.6f, distance * 0.0024f,
                distance * 0.00067f);
    for (int i = 0; i < layer.width; ++i) {
        const float x = layer.x_at(i);
        const float u = x / (0.63f * distance);
        const float range = fractal(u + seed, 13.25f + seed, 5);
        const float folds = fractal(u * 3.6f - seed, 7.2f, 5);
        const float crest = base + amplitude * (range + 0.35f * folds)
                          + distance * 0.0015f * noise(u * 172.6f - 9, seed + .3f);
        const float exposure = noise(u * 8.1f, seed + .31f);
        const float grit = noise(u * 195, seed + .81f);
        for (int j = 0; j < layer.height && j * layer.sz <= crest + layer.sz; ++j) {
            const float z = j * layer.sz;
            const float contour = sat((crest - z) / layer.sz + .55f);
            const float flow = (x + (crest - z) * (exposure - .5f) * 0.74f) / distance;
            const float grove = fractal(flow * 17.7f + 156.2f, z / distance * 44 + 51.8f, 4);
            const float atmosphere = smooth(0, crest * 1.08f, z) * .30f;
            const float streaks = noise(flow * 29.6f + 13.4f, z / distance * 14.3f + seed);
            const RGB sun = RGB{.101f, .108f, .097f}
                          * (0.49f * grove + .27f * streaks + .11f * exposure + .13f * grit);
            layer.over(i, j, mix(tree + sun, air, .34f + atmosphere), contour);
        }
    }
    return layer;
}

struct Crown {
    float x, z, rx, rz;
};

void tree(Layer& layer, float x, float h, float w, int id, RGB leaf, RGB haze) {
    const bool evergreen = random(id, 33) > .77f;
    const float lift = .018f + random(id, 312) * .19f;
    const float trunk = std::clamp(w * .037f, .028f, .24f);
    const float lean = w * (random(id, 37) - .5f) * .34f;
    std::array<Crown, 8> crowns{};
    for (int k = 0; k < 8; ++k) {
        const float spread = (random(id, 61 + k) - .5f) * w * .91f;
        const float centre = .24f + .61f * random(id, 71 + k);
        const float profile = evergreen ? 1.21f - centre * .91f : 1.0f;
        crowns[k] = {spread * profile + lean * centre, centre * h,
                     w * profile * (.145f + .205f * random(id, 104 + k)),
                     h * (.10f + .16f * random(id, 90 + k))};
    }
    crowns[0] = {lean * .87f, h * .853f, w * (evergreen ? .135f : .275f), h * .147f};

    const float tone = (random(id, 250) - .5f) * .065f;
    const float density = .81f + random(id, 134) * .19f;
    const float depth = -layer.y;
    const RGB bark = mix({.17f, .155f, .138f}, haze, std::min(.55f, depth * .0025f));
    const int i0 = std::max(0, int((x - w * .85f - layer.left) / layer.sx));
    const int i1 = std::min(layer.width, 2 + int((x + w * .85f - layer.left) / layer.sx));
    const int j1 = std::min(layer.height, 2 + int(h * 1.13f / layer.sz));
    for (int j = 0; j < j1; ++j) {
        const float z = j * layer.sz;
        const float taper = z / h;
        for (int i = i0; i < i1; ++i) {
            const float u = layer.x_at(i) - x;
            const float stem = sat((trunk * (1 - taper) - std::abs(u - lean * taper))
                                   / layer.sx + .48f);
            if (stem > 0 && taper < .84f) layer.over(i, j, bark, stem);
            if (taper < lift) continue;

            float canopy = -1.0f;
            for (const Crown& c : crowns) {
                const float dx = (u - c.x) / c.rx;
                const float dz = (z - c.z) / c.rz;
                canopy = std::max(canopy, 1 - (dx * dx + dz * dz));
            }
            if (canopy < -.54f) continue;
            const float twigs = noise(u / w * 19.7f + id * .12f, taper * 22.6f + 58);
            const float leaves = noise(u / w * 54.2f - 25, taper * 55.4f + id * .07f);
            const float clusters = noise(u / w * 6.8f - id * .21f, taper * 8.9f);
            const float ravels = noise(u / w * 34.1f + 13.1f, taper * 14.9f - id * .085f);
            const float edge = canopy + .49f * (twigs - .5f) + .34f * (leaves - .5f)
                             + .20f * (ravels - .62f);
            const float holes = .72f + .46f * smooth(.24f, .75f, twigs * .49f + leaves * .51f);
            const float a = smooth(-.071f, .137f, edge)
                          * std::min(1.0f, holes * density + canopy * .21f);
            if (a < .015f) continue;

            const float top = smooth(.31f, 1.0f, taper);
            const float spread = noise(u / w * 2.62f - id * .17f, taper * 3.94f);
            const float local_light = tone + .124f * clusters + .102f * twigs + .034f * leaves
                                    + .039f * top + .032f * spread - .047f;
            const RGB needles = leaf + RGB{.85f, 1, .84f} * local_light;
            const RGB colour = mix(needles, haze, std::min(.54f, depth * .0026f) + top * .045f);
            layer.over(i, j, colour, a);
        }
    }
}

Layer grove(float y, bool shrubs, int seed) {
    const float distance = -y;
    const float start = -distance * 3.0f - 45, finish = distance * 2.7f + 160;
    const float spacing = shrubs ? .97f : 2.51f;
    Layer layer(y, start, finish, shrubs ? 3.0f : 14.5f,
                shrubs ? .045f : .078f, shrubs ? .032f : .060f);
    const int count = int((finish - start) / spacing);
    for (int k = 0; k < count; ++k) {
        const int id = k + seed;
        const float x = start + (k + random(id, 211) * 1.7f) * spacing;
        const float thicket = smooth(.25f, .75f, noise(x * .044f + seed, .24f));
        const float occupancy = shrubs ? .58f + .40f * thicket : .09f + .87f * thicket;
        if (random(id, 191) > occupancy) continue;
        const float scale = .44f + .96f * random(id, 181);
        const float h = shrubs ? .62f + .96f * thicket : 4.95f + 1.20f * thicket;
        const float w = shrubs ? 2.25f : 6.30f + 3.2f * random(id, 193);
        tree(layer, x, h * scale, w * scale, id,
             shrubs ? RGB{.15f, .175f, .13f} : RGB{.102f, .14f, .134f},
             {.535f, .586f, .595f});
    }
    return layer;
}

Layer buildings() {
    Layer layer(-171, -525, 205, 10.2f, .19f, .111f);
    struct Building { float left, right, h, gable; };
    const Building sites[] = {
        {-288, -255, 5.1f, 1.04f}, {-194, -156, 4.8f, .82f},
        {-134, -92, 5.1f, .97f}, {-73, -60, 4.1f, .59f},
        {-49, -14, 5.7f, 1.17f}, {42, 67, 4.65f, .88f},
        {79, 112, 5.1f, 1.03f},
        {148, 184, 5.22f, .73f},
    };
    for (const Building& s : sites) {
        for (int i = 0; i < layer.width; ++i) {
            const float x = layer.x_at(i);
            if (x < s.left - 0.18f || x > s.right + .18f) continue;
            const float q = (x - s.left) / (s.right - s.left);
            const float roof = s.h + (1 - std::abs(2 * q - 1)) * s.gable;
            const float joint = std::abs(std::remainder(x - s.left, 3.47f));
            const RGB facade = mix({.306f, .337f, .337f}, {.465f, .502f, .497f},
                                   .61f + .15f * noise(x * .33f, 42));
            const float bay = std::abs(std::remainder(x - s.left - 1.6f, 5.9f));
            const bool lamp = random(int(std::floor((x - s.left) / 5.9f)), int(s.left)) > .71f;
            for (int j = 0; j < layer.height && j * layer.sz <= roof + layer.sz; ++j) {
                const float z = j * layer.sz;
                const float render = noise(x * 3.7f + 9, z * 6.8f + 5);
                RGB c = (z >= s.h ? RGB{.331f, .383f, .402f} : facade)
                      * (.91f + .06f * render + .12f * smooth(0, s.h, z));
                if (std::abs(z - s.h) < .105f) c = {.482f, .520f, .514f};
                if (z < s.h && joint < .08f) c = c * .86f;
                if (bay < .86f && z > 2.70f && z < 3.15f) {
                    c = lamp ? RGB{.60f, .527f, .388f} : RGB{.304f, .345f, .354f};
                    if (bay < .07f) c = c * .81f;
                }
                if (z < 2.48f && bay > 1.81f) c = mix(c, {.328f, .370f, .38f}, .33f);
                layer.over(i, j, mix(c, {.60f, .631f, .638f}, .37f), sat((roof - z) / layer.sz + .53f));
            }
        }
    }
    return layer;
}

Layer verges(float y, int seed) {
    Layer layer(y, -120, 168, .64f, .018f, .014f);
    const int count = 870;
    for (int k = 0; k < count; ++k) {
        const int id = seed + k;
        const float x = layer.left + (k + random(id, 12)) * .337f;
        const float clump = noise(x * .255f + seed, .81f);
        if (clump < .29f) continue;
        const float scale = .67f + .68f * random(id, 92);
        const float tone = random(id, 23);
        const RGB blade = mix({.218f, .254f, .172f}, {.441f, .422f, .292f}, tone);
        for (int stalk = 0; stalk < 8; ++stalk) {
            const float s = (random(id, stalk + 170) - .5f) * .36f * scale;
            const float lean = s * (1.3f + random(id, stalk + 219));
            const float h = (.10f + .37f * random(id, stalk + 127)) * scale;
            const float hue = random(id, stalk + 191);
            for (int j = 0; j * layer.sz < h && j < layer.height; ++j) {
                const float z = j * layer.sz / h;
                const float blade_x = (x + s + z * z * lean - layer.left) / layer.sx;
                const int i = int(blade_x);
                const float opacity = (.52f + .39f * hue) * (1 - z * .83f);
                const RGB c = blade * (.92f + .16f * hue + .14f * z);
                if (i >= 0 && i + 1 < layer.width) {
                    layer.over(i, j, c, opacity * (1 - (blade_x - i)));
                    layer.over(i + 1, j, c, opacity * (blade_x - i));
                }
            }
        }
    }
    return layer;
}

Layer lamps() {
    Layer layer(-38.53f, -139, 153, 6.4f, .035f, .033f);
    const float positions[] = {-116.2f, -88.1f, -51.8f, -24.38f, 9.8f, 47.6f, 78.4f, 115.6f};
    for (float x : positions) {
        const float height = 4.59f + .47f * random(int(x), 137);
        const int i0 = int((x - .33f - layer.left) / layer.sx);
        const int i1 = int((x + 1.31f - layer.left) / layer.sx);
        for (int j = 0; j * layer.sz < height + .26f; ++j) {
            const float z = j * layer.sz;
            for (int i = i0; i < i1; ++i) {
                const float u = layer.x_at(i) - x;
                const float pole = .039f - std::abs(u) - .013f * z / height;
                if (pole > -.02f && z < height - .087f) {
                    const RGB end = mix({.264f, .286f, .284f}, {.445f, .472f, .473f},
                                        sat(.5f + u * 14.0f));
                    layer.over(i, j, end, sat(pole / layer.sx + .55f));
                }
                const float bend = height - .44f * std::exp(-6.2f * std::max(u, 0.0f));
                if (u >= 0 && u < .80f) {
                    const float arm = sat((.02f - std::abs(z - bend)) / layer.sz + .5f);
                    layer.over(i, j, {.333f, .369f, .372f}, arm);
                }
                const float ux = u - .82f, vz = z - height;
                const float glow = std::exp(-91.0f * (ux * ux + 1.55f * vz * vz));
                layer.over(i, j, {.829f, .685f, .465f}, .31f * glow);
                const float head = std::abs(ux) / .163f + std::abs(vz) / .047f;
                if (head < 1.1f) {
                    layer.over(i, j, vz < 0 ? RGB{.853f, .708f, .467f} :
                                             RGB{.389f, .408f, .398f},
                               sat((1.14f - head) * 3.24f));
                }
            }
        }
    }
    return layer;
}

RGB guard(RGB behind, float x, float z, float t, float focal);

RGB road(float x, float y, float distance, float dx, float dy, float dz, float focal,
         const Sky& sky, bool detail) {
    constexpr RGB base{.261f, .272f, .279f};
    const float abs_y = std::abs(y);
    const float lens = distance / focal;
    const float xy_footprint = lens * (1 + 0.59f / std::max(.019f, -dz));
    const float shoulder = smooth(5.84f, 6.44f, abs_y);
    const float road_margin = smooth(5.0f, 6.12f, abs_y);
    RGB c = mix(base, {.282f, .290f, .286f}, road_margin * .29f);

    if (detail && shoulder < .998f) {
        const float camber_water = noise(x * .12f + 81, y * .39f - 47);
        const float stain = noise(x * .28f - 5, y * .76f + 22);
        const float weave = noise(x * 1.89f + 48, y * 3.14f);
        const float displace = noise(x * .43f - 62, y * 1.39f + 8);
        const float runoff = noise(x * .76f + 94, y * 1.25f + 1.19f * displace);
        const float ruts = noise(x * .090f - 39, y * 2.05f + .45f * stain);
        const float gravel_mip = 1 - smooth(.062f, .26f, xy_footprint);
        const float grain_mip = 1 - smooth(.027f, .095f, xy_footprint);
        const float gravel = mix(.5f, noise(x * 14.5f + 7.8f, y * 16.9f - 4.7f), gravel_mip);
        const float grain = mix(.5f, noise(x * 41.7f + 61.8f, y * 44.1f + 22), grain_mip);
        const float pits = noise(x * 5.62f - 12, y * 6.89f + 35);
        const float rut = .63f * ruts + .37f * stain;
        const float aggregate = (gravel - .51f) * .10f + (grain - .50f) * .061f
                              + (pits - .5f) * .015f;

        const float seam_y = .69f + .095f * (noise(x * .43f - 19, 71.8f) - .5f);
        const float seam_fade = .75f - .48f * camber_water;
        const float cut = smooth(.036f + lens * .32f, .006f, std::abs(y - seam_y)) * seam_fade;
        const float patched = std::abs(x - 17.5f - .97f * y
                                     - .58f * noise(y * 1.45f + 74, 22.11f));
        const float filled_joint = smooth(.036f + lens * .19f, .010f, patched) * .68f;
        const float stains = .049f * (stain - .45f) + .022f * (weave - .52f)
                           + .036f * (rut - .46f) - .049f * cut - .064f * filled_joint;
        c = c + RGB{.96f, 1.0f, 1.03f} * (aggregate + stains);
        const float flow = noise(x * .22f + .19f * displace, y * .84f - .64f * displace);
        const float water = .28f * camber_water + .29f * runoff + .14f * rut + .29f * flow;
        const float wetness = smooth(.30f, .64f, water);
        const float pools = smooth(.535f, .665f, water + .025f * weave);
        const float grazing = smooth(.35f, .015f, -dz);
        const float film = (.19f * wetness + .155f * pools + .048f * camber_water) * grazing;
        const float ripple = (.044f * (weave - .48f) + .023f * (pits - .49f)) * (1 - .81f * pools);
        const float az_jitter = .062f * (displace - .5f);
        const float reflected_z = std::max(.008f, -.83f * dz + ripple);
        RGB mirror = sky.sample(dx + dy * az_jitter, dy - dx * az_jitter, reflected_z);
        if (dy < -.013f) {
            const float t = (-7.65f - y) / dy;
            const float z = t * reflected_z;
            if (z > 0 && z < .89f) {
                const RGB rail = guard(mirror, x + t * dx, z, distance + t, focal * .23f);
                mirror = mix(mirror, rail, .31f + .61f * pools);
            }
        }
        const float mirror_variation = smooth(.32f, .67f, rut + .29f * (weave - .5f));
        const RGB reflection = mix({.386f, .414f, .442f}, mirror, .62f + .36f * pools)
                             * (.9f + .09f * mirror_variation);
        c = c * (1 - .125f * wetness) + reflection * film;
    }

    if (shoulder > .001f) {
        const float grit = noise(x * 14.2f + 98, y * 15.9f);
        const float earth = noise(x * .51f - 42, y * .69f + 36);
        const float scatter = noise(x * 3.97f - 31, y * 6.50f + 9);
        const float bank = smooth(7.04f, 8.90f, abs_y + earth * .50f + scatter * .38f);
        const RGB gravel = RGB{.377f, .365f, .324f}
                         + RGB{.071f, .067f, .071f} * (earth + .75f * grit - .93f);
        const float field = noise(x * .23f + 27, y * .40f + 56);
        RGB grass = mix({.255f, .266f, .208f}, {.353f, .361f, .273f}, field)
                  + RGB{.043f, .048f, .038f} * (scatter + .4f * grit - .82f);
        const float shade = smooth(.42f, .04f, std::abs(y + 7.67f));
        grass = grass * (1 - .12f * shade);
        c = mix(c, mix(gravel, grass, bank), shoulder);
    }

    const float yhalf = std::clamp(lens * (.94f + .76f * std::abs(dy) / std::max(.012f, -dz)),
                                   .004f, .29f);
    const float line_offset = std::abs(abs_y - 2.05f);
    if (line_offset < .135f + yhalf) {
        const float width = y > 0 ? .0575f : .071f;
        const float edge = .018f * (noise(x * 11.1f, y + 38) - .5f);
        float stripe = sat((width + edge - line_offset) / yhalf + .5f);
        if (y < 0) {
            const float join = std::abs(std::remainder(x - .65f, 10.3f));
            const float xhalf = std::clamp(lens * .46f * (1 + .57f * std::abs(dx) / std::max(.015f, -dz)),
                                           .004f, .57f);
            stripe *= sat((1.64f - join) / xhalf + .5f);
        }
        const float abrasion = noise(x * 24.3f + 17, y * 41.9f - 8)
                             * noise(x * 6.1f - 9, y * 21.3f + 22);
        const RGB paint = mix({.458f, .469f, .454f}, {.728f, .733f, .700f}, 1 - .95f * abrasion);
        c = mix(c, paint, stripe);
    }
    const float grass_haze = smooth(18, 232, distance);
    return mix(c, {.550f, .578f, .572f}, grass_haze * .57f);
}

float strip(float x, float centre, float half_width, float antialias) {
    return sat((half_width - std::abs(x - centre)) / antialias + .5f);
}

RGB guard(RGB behind, float x, float z, float t, float focal) {
    const float aa = std::max(t / focal, .002f);
    const float column_x = std::remainder(x - .46f, 4.24f);
    const float footing = strip(column_x, 0, .061f, aa * 1.48f)
                        * strip(z, .346f, .355f, aa);
    if (footing > 0) {
        const RGB post = mix({.272f, .280f, .264f}, {.349f, .372f, .374f},
                             sat(.46f + column_x * 5.4f));
        behind = mix(behind, post, footing);
    }

    const float beam = strip(z, .698f, .148f, aa);
    if (beam < .001f) return behind;
    const float patina = noise(x * .74f + 7, z * 13.6f)
                       + .48f * noise(x * 16.3f - 96, z * 35.1f);
    const float joint = strip(std::remainder(x + 1.32f, 8.48f), 0, .018f, aa);
    const float upper = strip(z, .814f, .029f, aa);
    const float lower = strip(z, .587f, .021f, aa);
    const float fold = strip(z, .709f, .017f, aa);
    const float ridge = strip(z, .679f, .010f, aa);
    const float edge = strip(z, .842f, .005f, aa);
    const float scratches = noise(x * 26.6f + z * 12.4f, z * 38.1f + 79);
    const float runoff = noise(x * 13.52f + z * 1.45f, z * 4.27f - 93.2f);
    const float measure = .68f + .095f * patina - .10f * joint + .29f * upper
                        + .13f * lower - .21f * fold + .105f * ridge + .22f * edge
                        + .044f * scratches - .046f * runoff;
    RGB galvanized = RGB{.541f, .566f, .589f} * measure;
    const float bolts = strip(column_x, 0, .0145f, aa)
                       * strip(z, .646f, .0109f, aa);
    galvanized = mix(galvanized, {.25f, .25f, .238f}, bolts * .77f);
    const float marker = strip(std::remainder(x - 9.1f, 19.1f), 0, .055f, aa)
                       * strip(z, .741f, .041f, aa);
    galvanized = mix(galvanized, {.745f, .534f, .265f}, marker);
    return mix(behind, galvanized, beam);
}

class World {
    Sky sky;
    std::vector<Layer> layers;

    RGB backdrop(float ex, float ey, float ez, float dx, float dy, float dz,
                 float ground) const {
        RGB sum{0, 0, 0};
        float remaining = 1;
        if (dy < -.001f) {
            const float reciprocal = 1 / dy;
            for (const auto& layer : layers) {
                const float t = (layer.y - ey) * reciprocal;
                if (t <= 0 || t >= ground) continue;
                const Pixel p = layer.sample(ex + t * dx, ez + t * dz);
                if (p.a == 0) continue;
                const float a = p.a / 255.0f;
                sum = sum + unpack(p) * (remaining * a);
                remaining *= 1 - a;
                if (remaining <= .001f) return sum;
            }
        }
        if (ground < 1.e5f) {
            const RGB land = road(ex + ground * dx, ey + ground * dy, ground, dx, dy, dz, 1,
                                  sky, false);
            return sum + land * remaining;
        }
        return sum + sky.sample(dx, dy, dz) * remaining;
    }

public:
    World() {
        layers.reserve(12);
        layers.push_back(verges(-9.6f, 636));
        layers.push_back(verges(-12.9f, 286));
        layers.push_back(grove(-14.8f, true, 740));
        layers.push_back(grove(-27.5f, true, 175));
        layers.push_back(lamps());
        layers.push_back(grove(-65.2f, false, 341));
        layers.push_back(grove(-107.1f, false, 918));
        layers.push_back(buildings());
        layers.push_back(ridge(-244, 2.6f, 10.6f, 27, {.263f,.317f,.307f}, {.546f,.592f,.604f}));
        layers.push_back(ridge(-565, 13.5f, 38.8f, 19, {.343f,.394f,.415f}, {.606f,.655f,.666f}));
        layers.push_back(ridge(-1470, 39.0f, 104.0f, 62, {.471f,.520f,.562f}, {.657f,.707f,.721f}));
        layers.push_back(ridge(-3140, 79.0f, 279.0f, 32, {.518f,.572f,.614f}, {.683f,.723f,.740f}));
    }

    void render(const double* camera, int width, int height, bool detail, uint8_t* output) const {
        const float ex = camera[0], ey = camera[1], ez = camera[2];
        const float f = camera[12], cx = camera[13], cy = camera[14];
        const float rx = camera[3] / f, ry = camera[4] / f, rz = camera[5] / f;
        const float ux = camera[6] / f, uy = camera[7] / f, uz = camera[8] / f;
        for (int j = 0; j < height; ++j) {
            const float dy_row = (j - cy) * uy + camera[10];
            const float dx_row = (j - cy) * ux + camera[9];
            const float dz_row = (j - cy) * uz + camera[11];
            for (int i = 0; i < width; ++i) {
                const float dx = dx_row + (i - cx) * rx;
                const float dy = dy_row + (i - cx) * ry;
                const float dz = dz_row + (i - cx) * rz;
                const float ground = dz < -.00001f ? -ez / dz : 1.e7f;
                const float y = ey + ground * dy;
                RGB c;
                if (ground < 1.e5f && y > -9.59f) {
                    c = road(ex + ground * dx, y, ground, dx, dy, dz, f, sky, detail);
                } else {
                    c = backdrop(ex, ey, ez, dx, dy, dz, ground);
                }
                if (dy < -.001f) {
                    const float t = (-7.65f - ey) / dy;
                    if (t > 0 && t < ground) {
                        const float z = ez + t * dz;
                        if (z > -.02f && z < .89f) {
                            c = guard(c, ex + t * dx, z, t, f);
                        }
                    }
                }
                output[0] = byte(c.b);
                output[1] = byte(c.g);
                output[2] = byte(c.r);
                output += 3;
            }
        }
    }
};
}  // namespace

extern "C" void* road033_create() {
    try { return new World; } catch (...) { return nullptr; }
}

extern "C" void road033_destroy(void* scene) {
    delete static_cast<World*>(scene);
}

extern "C" void road033_render(const void* scene, const double* camera, int width, int height,
                              bool detail, uint8_t* pixels) {
    static_cast<const World*>(scene)->render(camera, width, height, detail, pixels);
}
