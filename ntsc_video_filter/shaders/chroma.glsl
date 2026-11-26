uniform float weights[8];
uniform float artifacts;
void main() {
  vec2 p = gl_FragCoord.xy;
  vec4 middle = channels(p);
  vec2 uv = weights[0] * middle.yz;
  for (int j=1; j<=7; ++j) {
    vec2 d = vec2(float(j),0.);
    uv += weights[j] * (channels(p-d).yz + channels(p+d).yz);
  }
  // Recover wideband luma from the original voltage after baseband
  // chroma filtering and remodulation (svofski/CRT receiver).
  float a = angle(floor(p.x)*8. + 3., floor(p.y));
  float residual = middle.w - dot(uv, vec2(cos(a), sin(a)));
  float y = mix(middle.x, residual, .5 * artifacts);
  OUT = packChannels(y, uv, 0.);
}
