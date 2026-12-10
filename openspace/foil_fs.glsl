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
// by a mirror-like film that reflects the Sun, the Earth and black sky.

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

    // Metallized film: almost all of its light is reflected. Light 0 must be the Sun and
    // light 1 the Earth. The specular texture is the film's mirror reflectance.
    vec3 sun = lightDirectionsViewSpace[0];
    vec3 earth = lightDirectionsViewSpace[1];
    vec3 view = -normalize(in_data.positionCameraSpace.xyz);
    vec3 r = reflect(-view, normal);
    // Aluminised Kapton. The clear front face reflects uncoloured light (n = 1.7: 6.7 % head
    // on, more at grazing angles); the aluminium behind it is seen through the amber film
    // twice, along a longer path, so a deeper amber, at grazing angles.
    float cosv = clamp(dot(normal, view), 0.0, 1.0);
    float coat = 0.067 + 0.933 * pow(1.0 - cosv, 5.0);
    float cost = sqrt(1.0 - (1.0 - cosv * cosv) / 2.89);
    vec3 amber = pow(max(specularAlbedo, vec3(0.002)), vec3(1.0 / cost));
    float peak = max(amber.r, max(amber.g, amber.b));
    // The amber is deepened once more, since light in a fold bounces between its walls.
    vec3 film = (1.0 - coat) * (1.0 - coat) * amber * pow(amber / peak, vec3(0.8)) + coat;

    // Reflected Earth (67 deg half-angle from 550 km, so its horizon is at c = 0.39),
    // brightest where it is sunlit, with a crisp horizon; the rest of the sky is black.
    float c = dot(r, earth);
    float lit = 0.12 + 0.88 * smoothstep(-0.75, 0.85, dot(r, sun) + 0.35 * dot(earth, sun));
    vec3 sky = vec3(0.010);
    sky += smoothstep(0.22, 0.85, c) * lit * 0.50 * vec3(0.94, 0.97, 1.0);
    float rim = (c - 0.40) / 0.08;
    sky += exp(-rim * rim) * lit * 0.42 * vec3(0.88, 0.95, 1.0);
    // Folds block part of the sky. The diffuse texture holds how much of it each point sees;
    // treat that as a cone around the panel's normal and test the reflection and the Sun.
    vec3 panel = normalize(in_data.normalViewSpace);
    float edge = sqrt(1.0 - clamp(diffuseAlbedo.r, 0.0, 1.0));
    float openSky = smoothstep(edge - 0.35, edge + 0.25, dot(r, panel));
    float openSun = smoothstep(edge - 0.35, edge + 0.15, dot(sun, panel));
    sky *= mix(0.22, 1.0, openSky);

    vec3 totalLightColor = film * sky * 2.3 * diffuseIntensity;

    // Reflected Sun: a hard glint, its glow, and a broad sheen from unresolved wrinkles.
    // Widen the glint where the normal changes fast between pixels, so it does not flicker.
    float spread = dot(dFdx(normal), dFdx(normal)) + dot(dFdy(normal), dFdy(normal));
    float calm = 1.0 / (1.0 + 60.0 * min(spread, 0.5));
    float s = clamp(dot(r, sun), 0.0, 1.0);
    float glint = 5.0 * calm * pow(s, 260.0 * calm) + 1.3 * pow(s, 40.0) + 0.42 * pow(s, 6.0);
    glint *= smoothstep(-0.05, 0.15, dot(normal, sun));
    glint *= openSun * mix(0.3, 1.0, openSky);
    // The film is not a perfect mirror: a little sunlight is scattered, in its own colour.
    float haze = 0.10 * clamp(dot(normal, sun), 0.0, 1.0) * openSun;
    vec3 totalSpecularColor = (film * glint + haze * amber) * specularIntensity;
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
      // The Sun is blocked. The reflected Earth is dimmed as well, on sunlit panels only, so
      // that parts close to the film look attached to it
      totalSpecularColor *= shadowFactor;
      totalLightColor *= 1.0 - 0.6 * (1.0 - shadowFactor) * smoothstep(0.0, 0.2, dot(panel, sun));

      frag.color.rgb = totalLightColor + totalSpecularColor;
    }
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
