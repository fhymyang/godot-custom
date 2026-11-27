/**************************************************************************/
/*  temporal_directional_shadow.h                                        */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#pragma once

#include "core/math/vector3.h"
#include "servers/rendering/renderer_rd/shaders/effects/temporal_directional_shadow.glsl.gen.h"

class RenderSceneBuffersRD;

namespace RendererRD {

class TemporalDirectionalShadow {
public:
	enum Mode {
		MODE_TEMPORAL,
		MODE_SCREEN_SPACE,
		MODE_RAY_QUERY,
		MODE_MAX,
	};

private:
	TemporalDirectionalShadowShaderRD shader;
	RID version;
	RID pipelines[MODE_MAX];

public:
	struct History {
		RID texture;
		RID light;
		Vector3 direction;
		uint64_t frame = 0;
		Mode mode = MODE_TEMPORAL;
	};

	TemporalDirectionalShadow();
	~TemporalDirectionalShadow();

	bool supports_mode(Mode p_mode) const { return pipelines[p_mode].is_valid(); }
	bool render(Mode p_mode, RenderSceneBuffersRD &p_buffers, RID p_scene_uniforms, RID p_normals, RID p_shadow_sampler, RID p_tlas, bool p_use_shadow_map, History &r_history);
};

} // namespace RendererRD
