uniform vec2 size;
uniform float field;
uniform sampler2D source;
const float tau = 6.28318530718;
float angle(float sampleX, float line) {
  return mod(sampleX + mod(line, 3.0) * 4.0 + field, 12.0) * (tau / 12.0);
}
vec3 toYuv(vec3 rgb) {
  float y = dot(rgb, vec3(.299, .587, .114));
  return vec3(y, .492 * (rgb.b - y), .877 * (rgb.r - y));
}
// Biased RGBA8 works on WebGL1 without float textures. Preserve black,
// white and zero chroma exactly, with headroom for signal excursions.
float voltage(float v) { return (v * 128.0 + 64.0) / 255.0; }
vec4 packChannels(float y, vec2 uv, float signal) {
  return vec4(voltage(y), (128.0 + 128.0 * uv) / 255.0, voltage(signal));
}
vec4 channels(vec2 pos) {
  return (READ(source, pos / size) * 255.0 - vec4(64.,128.,128.,64.)) / 128.0;
}
