uniform float weights[5];
uniform vec4 colourTaps;
void main() {
  vec2 p = gl_FragCoord.xy;
  vec3 yuv = channels(p).xyz;
  float y = yuv.x * weights[0];
  vec2 uv = yuv.yz * colourTaps.x;
  for (int j=1; j<=4; ++j) {
    vec2 d = vec2(float(j),0.);
    vec3 left = channels(p-d).xyz;
    y += weights[j] * (left.x + channels(p+d).x);
    if (j == 1) uv += colourTaps.y * left.yz;
    if (j == 2) uv += colourTaps.z * left.yz;
    if (j == 3) uv += colourTaps.w * left.yz;
  }
  float r = y + uv.y / .877, b = y + uv.x / .492;
  OUT = vec4(r, (y - .299*r - .114*b)/.587, b, 1.);
}
