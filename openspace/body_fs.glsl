/*****************************************************************************************
 *                                                                                       *
 * OpenSpace                                                                             *
 *                                                                                       *
 * Copyright (c) 2014-2026                                                               *
 *                                                                                       *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this  *
 * software and associated documentation files (the "Software"), to deal in the Software *
 * without restriction, including without limitation the rights to use, copy, modify,    *
 * merge, publish, distribute, sublicense, and/or sell copies of the Software, and to    *
 * permit persons to whom the Software is furnished to do so, subject to the following   *
 * conditions:                                                                           *
 *                                                                                       *
 * The above copyright notice and this permission notice shall be included in all copies *
 * or substantial portions of the Software.                                              *
 *                                                                                       *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,   *
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A         *
 * PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT    *
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF  *
 * CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE  *
 * OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                                         *
 ****************************************************************************************/

// Modified from OpenSpace 0.22 modules/base/shaders/model_fs.glsl: the lighting is replaced
// by metal, paint and glass that reflect the Sun, the Earth and black sky.

#include "fragment.glsl"

in Data {
  vec4 positionCameraSpace;
  vec2 texCoords;
  vec3 normalViewSpace;
  vec3 color;
  float screenSpaceDepth;
  mat3 tbn;
  vec4 lightspacePosition;
} in_data;

uniform float ambientIntensity = 0.2;
uniform float diffuseIntensity = 1.0;
uniform float specularIntensity = 1.0;
uniform float specularPower = 100.0;
uniform bool performShading = true;

uniform bool use_forced_color = false;
uniform bool use_vertex_colors = false;
uniform bool has_texture_diffuse;
uniform bool has_texture_normal;
uniform bool has_texture_specular;
uniform bool has_color_specular;

uniform sampler2D texture_diffuse;
uniform sampler2D texture_normal;
uniform sampler2D texture_specular;

uniform vec4 color_diffuse;
uniform vec4 color_specular;
uniform float opacity = 1.0;

uniform int nLightSources;
uniform vec3 lightDirectionsViewSpace[8];
uniform float lightIntensities[8];

uniform bool performManualDepthTest = false;
uniform sampler2D gBufferDepthTexture;

uniform vec2 resolution;

// See renderableglobe and renderer_fs.glsl
uniform bool has_shadow_depth_map;
uniform sampler2D shadow_depth_map;

uniform bool has_override_color;
uniform vec4 override_color;


// Light arriving along d from the Earth seen from 550 km (D = distance from its centre in
// Earth radii), blurred for rough surfaces. Day or night is taken where d meets the ground.
vec3 earthlight(vec3 d, float blur, vec3 sun, vec3 earth) {
  const float D = 1.086;
  float c = dot(d, earth);
  float w = 0.02 + 0.55 * blur;
  float seen = smoothstep(0.39 - w, 0.39 + w, c);
  float s = sqrt(max(1.0 - D * D * (1.0 - c * c), 0.0));
  vec3 up = normalize((D * c - s) * d - D * earth);
  float day = smoothstep(-0.12 - 0.5 * blur, 0.45 + 0.5 * blur, dot(up, sun));
  float rim = (c - 0.41) / (0.05 + 0.3 * blur);
  return (seen * vec3(0.60, 0.65, 0.71) + 0.6 * exp(-rim * rim) * vec3(0.36, 0.43, 0.53)) *
         (0.04 + 0.96 * day);
}


// OpenSpace brightens the finished frame with 1 - exp2(-3.7 c) and then pow(c, 1 / 0.95) (default
// exposure and gamma), which flattens highlights and lifts shadows. This is the inverse, so that
// a colour c is shown as pow(c, 0.8).
vec3 undoToneMapping(vec3 c) {
  return -log2(1.0 - pow(clamp(c, 0.0, 0.985), vec3(0.8 * 0.95))) / 3.7;
}


Fragment getFragment() {
  Fragment frag;
  frag.depth = in_data.screenSpaceDepth;
  frag.gPosition = in_data.positionCameraSpace;
  frag.gNormal = vec4(in_data.normalViewSpace, 0.0);
  frag.disableLDR2HDR = true;
  frag.color.a = opacity;

  if (performManualDepthTest) {
    // gl_FragCoord.x goes from 0 to resolution.x and gl_FragCoord.y goes from 0 to
    // resolution.y, need to normalize it
    vec2 texCoords = gl_FragCoord.xy / resolution;

    // Manual depth test
    float gBufferDepth = denormalizeFloat(texture(gBufferDepthTexture, texCoords).x);
    if (in_data.screenSpaceDepth > gBufferDepth) {
      frag.color = vec4(0.0);
      frag.depth = gBufferDepth;
      return frag;
    }
  }

  // Render invisible mesh with flashy procedural material
  if (use_forced_color) {
    vec3 adjustedPos = floor(in_data.positionCameraSpace.xyz / 500.0);
    float chessboard = adjustedPos.x + adjustedPos.y + adjustedPos.z;
    chessboard = fract(chessboard * 0.5);
    chessboard *= 2.0;

    // Pink and complementary green in a chessboard pattern
    frag.color.rgb = mix(vec3(1.0, 0.0, 0.8), vec3(0.0, 1.0, 0.2), chessboard);
    return frag;
  }

  // Base color
  vec4 diffuseAlbedo =
    has_texture_diffuse ? texture(texture_diffuse, in_data.texCoords) : color_diffuse;

  // Multiply with vertex color if specified
  if (use_vertex_colors) {
    diffuseAlbedo.rgb *= in_data.color;

    // Make sure to not go beyond color range
    diffuseAlbedo = clamp(diffuseAlbedo, 0.0, 1.0);
  }

  if (performShading) {
    // Specular color
    vec3 specularAlbedo;
    if (has_texture_specular) {
      specularAlbedo = texture(texture_specular, in_data.texCoords).rgb;
    }
    else {
      specularAlbedo = has_color_specular ? color_specular.rgb : diffuseAlbedo.rgb;
    }

    // Bump mapping
    vec3 normal;
    if (has_texture_normal) {
      vec3 normalAlbedo = texture(texture_normal, in_data.texCoords).rgb;
      normalAlbedo = normalize(normalAlbedo * 2.0 - 1.0);
      normal = normalize(in_data.tbn * normalAlbedo);
    }
    else {
      normal = normalize(in_data.normalViewSpace);
    }
    frag.gNormal = vec4(normal, 0.0);

    // Light 0 must be the Sun and light 1 the Earth. The specular texture holds how metallic
    // (r), rough (g) and open (b) the surface is.
    vec3 sun = lightDirectionsViewSpace[0];
    vec3 earth = lightDirectionsViewSpace[1];
    vec3 view = -normalize(in_data.positionCameraSpace.xyz);
    vec3 base = diffuseAlbedo.rgb;
    float metal = specularAlbedo.r;
    // Roughen where the normal changes fast between pixels, so that glints do not flicker
    float spread = dot(dFdx(normal), dFdx(normal)) + dot(dFdy(normal), dFdy(normal));
    float rough = clamp(sqrt(specularAlbedo.g * specularAlbedo.g + min(0.5 * spread, 0.15)), 0.08, 1.0);
    vec3 f0 = mix(vec3(0.045), base, metal);
    vec3 body = base * (1.0 - metal);

    float nv = clamp(dot(normal, view), 0.02, 1.0);
    float nl = max(dot(normal, sun), 0.0);
    vec3 r = reflect(-view, normal);

    // Light from the Earth: a large, soft source below, and its blurred reflection.
    // The last factor is a fit to the reflectance of a rough surface (Karis 2014)
    vec4 k = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
    float k0 = min(k.x * k.x, exp2(-9.28 * nv)) * k.x + k.y;
    vec3 mirror = f0 * (-1.04 * k0 + k.z) + (1.04 * k0 + k.w);
    float wrap = pow(0.5 + 0.5 * dot(normal, earth), 1.5);
    float rs = max(dot(r, sun), 0.0);
    vec3 glow = earthlight(r, rough, sun, earth) + 0.30 * rs * rs +
                (1.0 - rough) * (0.7 * pow(rs, 8.0) + 1.5 * pow(rs, 40.0)) + 0.05;
    vec3 totalLightColor =
      body * (0.75 * wrap * earthlight(earth, 1.0, sun, earth) + 0.06) + mirror * glow * 1.25;
    totalLightColor *= specularAlbedo.b * diffuseIntensity;

    // Sunlight: diffuse, and a GGX highlight
    vec3 halfway = normalize(sun + view);
    float a2 = pow(rough, 4.0);
    float nh = max(dot(normal, halfway), 0.0);
    float lh = max(dot(sun, halfway), 0.05);
    float q = nh * nh * (a2 - 1.0) + 1.0;
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - lh, 5.0);
    vec3 highlight = fresnel * min(a2 / (q * q) / (4.0 * lh * lh * (rough + 0.5)), 12.0);
    vec3 totalSpecularColor = (0.85 * body + highlight * specularIntensity) * nl * mix(0.5, 1.0, specularAlbedo.b);
    frag.color.rgb = totalLightColor + totalSpecularColor;

    if (has_shadow_depth_map) {
      const float Bias = 0.0005;
      vec3 coords =
        0.5 + 0.5 * in_data.lightspacePosition.xyz / in_data.lightspacePosition.w;

      // Any fragment that is behind the stored depth is in shadow, multisampling for
      // smoother shadows
      const int ShadowFilterSize = 3;
      int accum = 0;
      vec2 stepSize = 1.0 / textureSize(shadow_depth_map, 0);
      for (int x = -ShadowFilterSize; x <= ShadowFilterSize; x++) {
        for (int y = -ShadowFilterSize; y <= ShadowFilterSize; y++) {
          float depth = texture(
            shadow_depth_map,
            coords.xy + vec2(x * stepSize.x, y * stepSize.y)
          ).r;
          if (coords.z < 1.0 && depth > coords.z - Bias) {
            accum++;
          }
        }
      }

      // Scale the accumulated shadow factor to [0, 1]
      const float Norm = pow(2.0 * ShadowFilterSize + 1, 2.0);
      float shadowFactor = float(accum) / Norm;
      // Only the Sun is blocked, but its glow in the reflections goes with it
      totalSpecularColor *= shadowFactor;
      totalLightColor *= mix(0.7, 1.0, shadowFactor);

      frag.color.rgb = totalLightColor + totalSpecularColor;
    }

    // Ease bright areas towards white instead of clipping them
    vec3 over = max(frag.color.rgb - 0.5, 0.0);
    frag.color.rgb = min(frag.color.rgb, 0.5) + 0.5 * over / (over + 0.5);
    frag.color.rgb = undoToneMapping(frag.color.rgb);
  }
  else {
    frag.color.rgb = diffuseAlbedo.rgb;
  }

  frag.color.a = diffuseAlbedo.a * opacity;

  if (has_override_color) {
    frag.color = override_color;
  }

  return frag;
}
