
#include "compute_normal.h"
#include "stopwatch.h"
#include "knearests.h"
#include "voronoi.h"

__device__ int nbpts;
__device__ size_t pts_pitch_in_bytes = 0;

__device__ float4 minus4(float4 A, float4 B) {
	return make_float4(A.x - B.x, A.y - B.y, A.z - B.z, A.w - B.w);
}
__device__ float3 minus3(float3 A, float3 B) {
	return make_float3(A.x - B.x, A.y - B.y, A.z - B.z);
}
__device__ float4 plus4(float4 A, float4 B) {
	return make_float4(A.x + B.x, A.y + B.y, A.z + B.z, A.w + B.w);
}
__device__ float dot4(float4 A, float4 B) {
	return A.x*B.x + A.y*B.y + A.z*B.z + A.w*B.w;
}
__device__ float dot3(float4 A, float4 B) {
	return A.x*B.x + A.y*B.y + A.z*B.z;
}
__device__ float dot3(float3 A, float3 B) {
	return A.x * B.x + A.y * B.y + A.z * B.z;
}
__device__ float4 mul3(float s, float4 A) {
	return make_float4(s*A.x, s*A.y, s*A.z, 1.);
}
__device__ float4 cross3(float4 A, float4 B) {
	return make_float4(A.y*B.z - A.z*B.y, A.z*B.x - A.x*B.z, A.x*B.y - A.y*B.x, 0);
}
__device__ float3 cross3(float3 A, float3 B) {
	return make_float3(A.y * B.z - A.z * B.y, A.z * B.x - A.x * B.z, A.x * B.y - A.y * B.x);
}
__device__ float4 plane_from_point_and_normal(float4 P, float4 n) {
	return  make_float4(n.x, n.y, n.z, -dot3(P, n));
}
__device__ float4 plane_from_point_and_normal(float3 P, float3 n) {
	return  make_float4(n.x, n.y, n.z, -dot3(P, n));
}
__device__ inline float det2x2(float a11, float a12, float a21, float a22) {
	return a11 * a22 - a12 * a21;
}
__device__ inline float det3x3(float a11, float a12, float a13, float a21, float a22, float a23, float a31, float a32, float a33) {
	return a11 * det2x2(a22, a23, a32, a33) - a21 * det2x2(a12, a13, a32, a33) + a31 * det2x2(a12, a13, a22, a23);
}

__device__ inline float det4x4(
	float a11, float a12, float a13, float a14,
	float a21, float a22, float a23, float a24,
	float a31, float a32, float a33, float a34,
	float a41, float a42, float a43, float a44
) {
	float m12 = a21 * a12 - a11 * a22;
	float m13 = a31 * a12 - a11 * a32;
	float m14 = a41 * a12 - a11 * a42;
float m23 = a31 * a22 - a21 * a32;
float m24 = a41 * a22 - a21 * a42;
float m34 = a41 * a32 - a31 * a42;

float m123 = m23 * a13 - m13 * a23 + m12 * a33;
float m124 = m24 * a13 - m14 * a23 + m12 * a43;
float m134 = m34 * a13 - m14 * a33 + m13 * a43;
float m234 = m34 * a23 - m24 * a33 + m23 * a43;

return (m234*a14 - m134 * a24 + m124 * a34 - m123 * a44);
}

__device__ inline double det2x2(double a11, double a12, double a21, double a22) {
	return a11 * a22 - a12 * a21;
}

__device__ inline double det3x3(double a11, double a12, double a13, double a21, double a22, double a23, double a31, double a32, double a33) {
	return a11 * det2x2(a22, a23, a32, a33) - a21 * det2x2(a12, a13, a32, a33) + a31 * det2x2(a12, a13, a22, a23);
}

__device__ inline double det4x4(
	double a11, double a12, double a13, double a14,
	double a21, double a22, double a23, double a24,
	double a31, double a32, double a33, double a34,
	double a41, double a42, double a43, double a44
) {
	double m12 = a21 * a12 - a11 * a22;
	double m13 = a31 * a12 - a11 * a32;
	double m14 = a41 * a12 - a11 * a42;
	double m23 = a31 * a22 - a21 * a32;
	double m24 = a41 * a22 - a21 * a42;
	double m34 = a41 * a32 - a31 * a42;

	double m123 = m23 * a13 - m13 * a23 + m12 * a33;
	double m124 = m24 * a13 - m14 * a23 + m12 * a43;
	double m134 = m34 * a13 - m14 * a33 + m13 * a43;
	double m234 = m34 * a23 - m24 * a33 + m23 * a43;

	return (m234*a14 - m134 * a24 + m124 * a34 - m123 * a44);
}

__device__ inline float get_tet_volume(float4 A, float4 B, float4 C) {
	return -det3x3(A.x, A.y, A.z, B.x, B.y, B.z, C.x, C.y, C.z) / 6.;
}
__device__ void get_tet_volume_and_barycenter(float4& bary, float& volume, float4 A, float4 B, float4 C, float4 D) {
	volume = get_tet_volume(minus4(A, D), minus4(B, D), minus4(C, D));
	bary = make_float4(.25f * (A.x + B.x + C.x + D.x), .25f * (A.y + B.y + C.y + D.y), .25f * (A.z + B.z + C.z + D.z), 1.0f);
}
__device__ float4 project_on_plane(float4 P, float4 plane) {
	float4 n = make_float4(plane.x, plane.y, plane.z, 0);
	float n_2 = dot4(n, n);
	float lambda = n_2 > 1e-2 ? (dot4(n, P) + plane.w) / n_2 : 0.0f;
	return plus4(P, mul3(-lambda, n));
}
template <typename T> __device__ void inline swap(T& a, T& b) { T c(a); a = b; b = c; }

__device__ float4 tri2plane(float3* vertices)
{
	float3 normal = cross3(minus3(vertices[1], vertices[0]), minus3(vertices[2], vertices[0]));
	return plane_from_point_and_normal(vertices[0], normal);
}

void cuda_check_error() {
	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) { fprintf(stderr, "Failed (1) (error code %s)!\n", cudaGetErrorString(err)); exit(EXIT_FAILURE); }
}

//----------------------------------WRAPPER
template <class T> struct GPUBuffer {
	void init(T* data) {
		IF_VERBOSE(std::cerr << "GPU: " << size * sizeof(T) / 1048576 << " Mb used" << std::endl);
		cpu_data = data;
		cuda_check(cudaMalloc((void**)& gpu_data, size * sizeof(T)));
		cpu2gpu();
	}
	GPUBuffer(std::vector<T>& v) { size = v.size(); init(v.data()); }
	~GPUBuffer() { cuda_check(cudaFree(gpu_data)); }

	void cpu2gpu() { cuda_check(cudaMemcpy(gpu_data, cpu_data, size * sizeof(T), cudaMemcpyHostToDevice)); }
	void gpu2cpu() { cuda_check(cudaMemcpy(cpu_data, gpu_data, size * sizeof(T), cudaMemcpyDeviceToHost)); }

	T* cpu_data;
	T* gpu_data;
	int size;
};
__global__ void set_weights_gpu(int nbpts, float* weights)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;
	weights[seed] = initial_weight;
}
void set_weights(int nbpts, float* weights)
{
	set_weights_gpu << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> > (nbpts, weights);
}

//__device__ ConvexCell::ConvexCell(int p_seed, float* p_pts, size_t pitch, Status* p_status) : pts_pitch(pitch), pts(p_pts)
__device__ ConvexCell::ConvexCell(int p_seed, float* p_pts, size_t pitch, Status* p_status, float* p_weight) : pts_pitch(pitch), pts(p_pts), weights(p_weight)
{
	float eps = .1f * 100;
	float xmin = -eps;
	float ymin = -eps;
	float zmin = -eps;
	float xmax = 1000 + eps;
	float ymax = 1000 + eps;
	float zmax = 1000 + eps;

	first_boundary_ = END_OF_LIST;
	FOR(i, _MAX_P_) boundary_next(i) = END_OF_LIST;
	voro_id = p_seed;
	if (pts_pitch)
		voro_seed = { pts[voro_id], pts[voro_id + pts_pitch], pts[voro_id + (pts_pitch << 1)], 1 };
	else
		voro_seed = { pts[3 * voro_id], pts[3 * voro_id + 1], pts[3 * voro_id + 2], 1 };
	status = p_status;
	*status = success;

	clip(0) = make_float4(1.0, 0.0, 0.0, -xmin);
	clip(1) = make_float4(-1.0, 0.0, 0.0, xmax);
	clip(2) = make_float4(0.0, 1.0, 0.0, -ymin);
	clip(3) = make_float4(0.0, -1.0, 0.0, ymax);
	clip(4) = make_float4(0.0, 0.0, 1.0, -zmin);
	clip(5) = make_float4(0.0, 0.0, -1.0, zmax);
	nb_v = 6;

	//clip(0) = make_float4(1.0, 0.0, 0.0, -(xmin - eps));
	//clip(1) = make_float4(-1.0, 0.0, 0.0, xmax + eps);
	//clip(2) = make_float4(0.0, 1.0, 0.0, -(ymin - eps));
	//clip(3) = make_float4(0.0, -1.0, 0.0, ymax + eps);
	//clip(4) = make_float4(0.0, 0.0, 1.0, -(zmin - eps));
	//clip(5) = make_float4(0.0, 0.0, -1.0, zmax + eps);

	tr(0) = make_uchar3(2, 5, 0);
	tr(1) = make_uchar3(5, 3, 0);
	tr(2) = make_uchar3(1, 5, 2);
	tr(3) = make_uchar3(5, 1, 3);
	tr(4) = make_uchar3(4, 2, 0);
	tr(5) = make_uchar3(4, 0, 3);
	tr(6) = make_uchar3(2, 4, 1);
	tr(7) = make_uchar3(4, 3, 1);
	nb_t = 8;

	// Add by Yaoyy, 21/05/2022
	neig(0) = -1;
	neig(1) = -1;
	neig(2) = -1;
	neig(3) = -1;
	neig(4) = -1;
	neig(5) = -1;
}
__device__ ConvexCell::ConvexCell(
	int p_seed, float* p_pts, size_t pitch, Status* p_status,
	int tid, float* vert, size_t vert_pitch,
	int* idx, size_t idx_pitch) : pts_pitch(pitch), pts(p_pts)
{
	first_boundary_ = END_OF_LIST;
	FOR(i, _MAX_P_) boundary_next(i) = END_OF_LIST;
	voro_id = p_seed;
	if (pts_pitch)
		voro_seed = { pts[voro_id], pts[voro_id + pts_pitch], pts[voro_id + (pts_pitch << 1)], 1 };
	else
		voro_seed = { pts[3 * voro_id], pts[3 * voro_id + 1], pts[3 * voro_id + 2], 1 };
	status = p_status;
	*status = success;

	int tet_sort_id[4][3] = { {2, 1, 3}, {0, 2, 3}, {1, 0, 3}, {0, 1, 2} }; // 4 faces of tet abcd: cbd acd bad abc

	FOR(i, 4)
	{
		float3 vertices[3];
		FOR(j, 3)
		{
			vertices[j] = {
				vert[idx[tid + (tet_sort_id[i][j] * idx_pitch)]],
				vert[idx[tid + (tet_sort_id[i][j] * idx_pitch)] + vert_pitch],
				vert[idx[tid + (tet_sort_id[i][j] * idx_pitch)] + (vert_pitch << 1)]
			};
		}
		clip(i) = tri2plane(vertices);
	}
	nb_v = 4;

	tr(0) = make_uchar3(1, 3, 2);
	tr(1) = make_uchar3(0, 1, 2);
	tr(2) = make_uchar3(0, 3, 1);
	tr(3) = make_uchar3(0, 2, 3);
	nb_t = 4;
}
__device__ ConvexCell::ConvexCell(VoronoiCell& vc, Status* p_status)
{
	first_boundary_ = END_OF_LIST;
	FOR(i, _MAX_P_) boundary_next(i) = END_OF_LIST;
	//voro_id = -1;
	voro_id = vc.voro_id;
	voro_seed = vc.voro_seed;
	nb_v = vc.nb_v;
	nb_t = vc.nb_t;

	FOR(i, nb_v) 
		clip(i) = vc.clip[i];
	FOR(i, nb_t)
		tr(i) = vc.tr[i];
	status = p_status;
	*status = vc.status;

	// Add by Yaoyy, 21/05/2022
	FOR(i, nb_v)
		neig(i) = vc.neig[i];
}



__device__ void  ConvexCell::clip_by_plane(int vid, int seed) {

	int cur_v = new_point(vid); // add new plane equation
	
	if (*status == vertex_overflow) return;
	float4 eqn = clip(cur_v);
	nb_r = 0;

	
	int i = 0;
	while (i < nb_t) { // for all vertices of the cell
		if (triangle_is_in_conflict(tr(i), eqn)) {
			
			nb_t--;
			swap(tr(i), tr(nb_t));
			nb_r++;
		}
		else i++;
	}

	if (*status == needs_exact_predicates) {
		return;
	}

	if (nb_r == 0) { // if no clips, then remove the plane equation
		nb_v--;
		return;
	}

	if (nb_t == 0)
	{
		*status = no_intersection;
		return;
	}

	// Step 2: compute cavity boundary
	compute_boundary(seed, 0);
	if (*status != success) return;
	if (first_boundary_ == END_OF_LIST) return;

	// Step 3: Triangulate cavity
	uchar cir = first_boundary_;
	do {
		new_triangle(cur_v, cir, boundary_next(cir));
		if (*status != success) return;
		cir = boundary_next(cir);
	} while (cir != first_boundary_);
}
__device__ void ConvexCell::clip_by_plane(float4 eqn, int seed)
{
	int cur_v = new_point(eqn);
	if (*status == vertex_overflow) return;
	nb_r = 0;

	int i = 0;
	while (i < nb_t) { // for all vertices of the cell
		if (triangle_is_in_conflict(tr(i), eqn)) {
			nb_t--;
			swap(tr(i), tr(nb_t));
			nb_r++;
		}
		else i++;
	}

	if (*status == needs_exact_predicates) {
		return;
	}

	if (nb_r == 0) { // if no clips, then remove the plane equation
		nb_v--;
		return;
	}
	if (nb_t == 0)
	{
		*status = no_intersection;
		return;
	}
	// Step 2: compute cavity boundary
	compute_boundary(seed, 1);
	if (*status != success && *status != security_radius_not_reached) return;
	if (first_boundary_ == END_OF_LIST) return;

	// Step 3: Triangulate cavity
	uchar cir = first_boundary_;
	do {
		new_triangle(cur_v, cir, boundary_next(cir));
		if (*status != success && *status != security_radius_not_reached) return;
		cir = boundary_next(cir);
	} while (cir != first_boundary_);
}
__device__ float4 ConvexCell::compute_triangle_point(uchar3 t, bool persp_divide) const {
	float4 pi1 = clip(t.x);
	float4 pi2 = clip(t.y);
	float4 pi3 = clip(t.z);
	float4 result;
	result.x = -det3x3(pi1.w, pi1.y, pi1.z, pi2.w, pi2.y, pi2.z, pi3.w, pi3.y, pi3.z);
	result.y = -det3x3(pi1.x, pi1.w, pi1.z, pi2.x, pi2.w, pi2.z, pi3.x, pi3.w, pi3.z);
	result.z = -det3x3(pi1.x, pi1.y, pi1.w, pi2.x, pi2.y, pi2.w, pi3.x, pi3.y, pi3.w);
	result.w = det3x3(pi1.x, pi1.y, pi1.z, pi2.x, pi2.y, pi2.z, pi3.x, pi3.y, pi3.z);
	if (persp_divide) return make_float4(result.x / result.w, result.y / result.w, result.z / result.w, 1);
	return result;
}
__device__ inline  uchar& ConvexCell::ith_plane(uchar t, int i) {
	return reinterpret_cast<uchar *>(&(tr(t)))[i];
}
__device__ int ConvexCell::new_point(int vid) {
	if (nb_v >= _MAX_P_) {
		*status = vertex_overflow;
		return -1;
	}

	/////////////////////////////////////////////////////////////////////////
	// Note:	New computation of clip plane of two adjacent point in power
	//			diagram. Different from the clip plane in voronoi diagram, 
	//			the bisector in power diagram is related to the weight of 
	//			the two adjacent points. 
	//
	//			To this end, here we extend the voronoi computation method 
	//			to power diagram computation. Let c_{ij} denote the point 
	//			located in the bisector plane of two adjacent points x_i 
	//			and x_j, d_{ij} represent the Euclidean distance of x_i and 
	//			x_j.
	//			** d_{ij} = ||x_j - x_i||
	//			** c_{ij} = x_i + 0.5 * ((w_i - w_j) / d_{ij}^2 + 1) * 
	//						(x_j - x_i)
	//
	// Add by Yaoyy, 09/05/22
	/////////////////////////////////////////////////////////////////////////
	//float4 B = point_from_ptr3(pts + 3 * vid);
	float weight_neig = (weights == nullptr) ? 0.0f : weight_from_index(vid);
	float weight_cur = (weights == nullptr) ? 0.0f : weight_from_index(voro_id);

	float4 B = point_from_index(vid);
	float4 dir = minus4(voro_seed, B);
	float d_ij = 0.5f * ((weight_cur - weight_neig) / dot3(dir, dir) + 1);

	float4 ave = plus4(voro_seed, mul3(-d_ij, dir));
	float dot = dot3(ave, dir);
	if (vid == 4658 && nb_v == 17 && voro_id == 2702) {
		//printf("voro_id %d clip(%d ) %f %f %f B %f %f %f \n", voro_id, nb_v, voro_seed.x, voro_seed.y, voro_seed.z, B.x, B.y, B.z);
	}
	clip(nb_v) = make_float4(dir.x, dir.y, dir.z, -dot);  // 保存这个点 所在的切面


	/////////////////////////////////////////////////////////////////////////
	// Note: Origin computation of clip plane of two adjacent point in 
	//			voronoi diagram
	// 
	// Add by Yaoyy, 09/05/2022
	/////////////////////////////////////////////////////////////////////////
	//float4 B = point_from_index(vid);
	//float4 dir = minus4(voro_seed, B);
	//float4 ave2 = plus4(voro_seed, B);
	//float dot = dot3(ave2, dir); // TODO safe to put dot4 here, dir.w = 0
	//clip(nb_v) = make_float4(dir.x, dir.y, dir.z, -dot / 2.f);

	/////////////////////////////////////////////////////////////////////////
	// Note: Test 
	// 
	// Add by Yaoyy, 09/18/2022
	/////////////////////////////////////////////////////////////////////////
	/*if (voro_id == 193 && vid == 1563) {
		float flag = clip(nb_v).x * ave2.x / 2.0f + clip(nb_v).y * ave2.y / 2.0f + clip(nb_v).z * ave2.z / 2.0f + clip(nb_v).w;
		printf("Plane:  %f, %f, %f, %f \nS193:  %f, %f, %f \nS194:  %f, %f, %f \nMid:  %f, %f, %f \nFlag:  %f\n",
			clip(nb_v).x, clip(nb_v).y, clip(nb_v).z, clip(nb_v).w,
			voro_seed.x, voro_seed.y, voro_seed.z,
			B.x, B.y, B.z,
			ave2.x / 2.0f, ave2.y / 2.0f, ave2.z / 2.0f,
			flag);
	}*/

	neig(nb_v) = vid;

	nb_v++;
	return nb_v - 1;
}
__device__ int ConvexCell::new_point(float4 eqn)
{
	if (nb_v >= _MAX_P_) {
		*status = vertex_overflow;
		return -1;
	}
	clip(nb_v) = eqn;
	neig(nb_v) = -1;
	nb_v++;
	return nb_v - 1;
}
__device__ void ConvexCell::new_triangle(uchar i, uchar j, uchar k) {
	if (nb_t + 1 >= _MAX_T_) {
		printf("triangle_overflow	%d v %f %f %f \n", voro_id, voro_seed.x, voro_seed.y, voro_seed.z);
		*status = triangle_overflow;
		return;
	}
	tr(nb_t) = make_uchar3(i, j, k);
	nb_t++;
}
__device__ void ConvexCell::compute_boundary(int seed, bool f) {

	// clean circular list of the boundary
	FOR(i, _MAX_P_) boundary_next(i) = END_OF_LIST;
	first_boundary_ = END_OF_LIST;

	int nb_iter = 0;
	uchar t = nb_t;
	while (nb_r > 0) {

		if (nb_iter++ > 200) {
			*status = inconsistent_boundary;
			return;
		}
		bool is_in_border[3];
		bool next_is_opp[3];
		FOR(e, 3)   is_in_border[e] = (boundary_next(ith_plane(t, e)) != END_OF_LIST);
		FOR(e, 3)   next_is_opp[e] = (boundary_next(ith_plane(t, (e + 1) % 3)) == ith_plane(t, e));

		bool new_border_is_simple = true;
		// check for non manifoldness
		FOR(e, 3) if (!next_is_opp[e] && !next_is_opp[(e + 1) % 3] && is_in_border[(e + 1) % 3]) new_border_is_simple = false;

		// check for more than one boundary ... or first triangle
		if (!next_is_opp[0] && !next_is_opp[1] && !next_is_opp[2]) {
			if (first_boundary_ == END_OF_LIST) {
				FOR(e, 3) boundary_next(ith_plane(t, e)) = ith_plane(t, (e + 1) % 3);
				first_boundary_ = tr(t).x;
			}
			else new_border_is_simple = false;
		}

		if (!new_border_is_simple) {
			t++;
			if (t == nb_t + nb_r) t = nb_t;
			continue;
		}

		// link next
		FOR(e, 3) if (!next_is_opp[e]) boundary_next(ith_plane(t, e)) = ith_plane(t, (e + 1) % 3);

		// destroy link from removed vertices
		FOR(e, 3)  if (next_is_opp[e] && next_is_opp[(e + 1) % 3]) {
			if (first_boundary_ == ith_plane(t, (e + 1) % 3)) first_boundary_ = boundary_next(ith_plane(t, (e + 1) % 3));
			boundary_next(ith_plane(t, (e + 1) % 3)) = END_OF_LIST;
		}

		//remove triangle from R, and restart iterating on R
		swap(tr(t), tr(nb_t + nb_r - 1));
		t = nb_t;
		nb_r--;
	}
}

__device__ bool ConvexCell::is_security_radius_reached(float4 last_neig, float& dis)
{
	// finds furthest voro vertex distance2
	float v_dist = 0;
	FOR(i, nb_t) {
		float4 pc = compute_triangle_point(tr(i));
		float4 diff = minus4(pc, voro_seed);
		float d2 = dot3(diff, diff); // TODO safe to put dot4 here, diff.w = 0
		v_dist = max(d2, v_dist);
	}
	//compare to new neighbors distance2
	float4 diff = minus4(last_neig, voro_seed); // TODO it really should take index of the neighbor instead of the float4, then would be safe to put dot4
	float d2 = dot3(diff, diff);
	dis = v_dist;
	return (d2 > 4 * v_dist);
}

__device__ float4 ConvexCell::point_from_index(int idx)
{
	if (pts_pitch)
		return { pts[idx], pts[idx + pts_pitch], pts[idx + (pts_pitch << 1)], 1 };
	else
		return { pts[3 * idx], pts[3 * idx + 1], pts[3 * idx + 2], 1 };
}
__device__ float ConvexCell::weight_from_index(int idx)
{
	return weights[idx];
}
__device__ bool ConvexCell::triangle_is_in_conflict_float(uchar3 t, float4 eqn) const {
	float4 pi1 = clip(t.x);
	float4 pi2 = clip(t.y);
	float4 pi3 = clip(t.z);
	float det = det4x4(
		pi1.x, pi2.x, pi3.x, eqn.x,
		pi1.y, pi2.y, pi3.y, eqn.y,
		pi1.z, pi2.z, pi3.z, eqn.z,
		pi1.w, pi2.w, pi3.w, eqn.w
	);

#ifdef USE_ARITHMETIC_FILTER
	float maxx = max4(fabsf(pi1.x), fabsf(pi2.x), fabsf(pi3.x), fabsf(eqn.x));
	float maxy = max4(fabsf(pi1.y), fabsf(pi2.y), fabsf(pi3.y), fabsf(eqn.y));
	float maxz = max4(fabsf(pi1.z), fabsf(pi2.z), fabsf(pi3.z), fabsf(eqn.z));

	// The constant is computed by the program 
	// in predicate_generator/
	float eps = 6.6876506e-05 * maxx * maxy * maxz;

	float min_max;
	float max_max;
	get_minmax3(min_max, max_max, maxx, maxy, maxz);

	eps *= (max_max * max_max);

	if (fabsf(det) < eps) {
		*status = needs_exact_predicates;
	}
#endif

	return (det > 0.0f);
}
__device__ bool ConvexCell::triangle_is_in_conflict_double(uchar3 t, float4 eqn_f) const {
	float4 pi1_f = clip(t.x);
	float4 pi2_f = clip(t.y);
	float4 pi3_f = clip(t.z);

	double4 eqn = make_double4(eqn_f.x, eqn_f.y, eqn_f.z, eqn_f.w);
	double4 pi1 = make_double4(pi1_f.x, pi1_f.y, pi1_f.z, pi1_f.w);
	double4 pi2 = make_double4(pi2_f.x, pi2_f.y, pi2_f.z, pi2_f.w);
	double4 pi3 = make_double4(pi3_f.x, pi3_f.y, pi3_f.z, pi3_f.w);

	double det = det4x4(
		pi1.x, pi2.x, pi3.x, eqn.x,
		pi1.y, pi2.y, pi3.y, eqn.y,
		pi1.z, pi2.z, pi3.z, eqn.z,
		pi1.w, pi2.w, pi3.w, eqn.w
	);

#ifdef USE_ARITHMETIC_FILTER
	double maxx = max4(fabs(pi1.x), fabs(pi2.x), fabs(pi3.x), fabs(eqn.x));
	double maxy = max4(fabs(pi1.y), fabs(pi2.y), fabs(pi3.y), fabs(eqn.y));
	double maxz = max4(fabs(pi1.z), fabs(pi2.z), fabs(pi3.z), fabs(eqn.z));

	// The constant is computed by the program 
	// in predicate_generator/
	double eps = 1.2466136531027298e-13 * maxx * maxy * maxz;

	double min_max;
	double max_max;
	get_minmax3(min_max, max_max, maxx, maxy, maxz);

	eps *= (max_max * max_max);

	if (fabs(det) < eps) {
		*status = needs_exact_predicates;
	}
#endif    

	return (det > 0.0f);
}
__device__ bool ConvexCell::triangle_is_on_surface(uchar3 t, float4 eqn) const {
	float4 pi1 = clip(t.x);
	float4 pi2 = clip(t.y);
	float4 pi3 = clip(t.z);
	float det = det4x4(
		pi1.x, pi2.x, pi3.x, eqn.x,
		pi1.y, pi2.y, pi3.y, eqn.y,
		pi1.z, pi2.z, pi3.z, eqn.z,
		pi1.w, pi2.w, pi3.w, eqn.w
	);
	return (det == 0.0f);
}


__device__ void get_tet_decomposition_of_vertex(ConvexCell& cc, int t, float4* P) {
	float4 C = cc.voro_seed;
	float4 A = cc.compute_triangle_point(tr(t));
	FOR(i, 3)  P[2 * i] = project_on_plane(C, clip(cc.ith_plane(t, i)));
	FOR(i, 3) P[2 * i + 1] = project_on_plane(A, plane_from_point_and_normal(C, cross3(minus4(P[2 * i], C), minus4(P[(2 * (i + 1)) % 6], C))));
}
__device__ inline void distance_of_pts(float3 A, float3 B, float& dis) {
	dis = sqrt((A.x - B.x) * (A.x - B.x) + (A.y - B.y) * (A.y - B.y) + (A.z - B.z) * (A.z - B.z));
}
__device__ inline void search_neig(int seed, int& a, int& b, int& c) {
	if (a == seed)
		return;
	else if (b == seed) {
		int tmp = b;
		b = c;
		c = a;
		a = tmp;
	}
	else if (c == seed) {
		int tmp = c;
		c = b;
		b = a;
		a = tmp;
	}
}
__device__ inline float lengthOfSide(float4 side) {
	return sqrt(side.x * side.x + side.y * side.y + side.z * side.z);
}
__device__ bool point_on_plane(float4 P, float3* vertices) {  // https://blog.csdn.net/yingyujianmo/article/details/49663695

	float3 ab = { vertices[1].x - vertices[0].x, vertices[1].y - vertices[0].y, vertices[1].z - vertices[0].z };
	float3 ac = { vertices[2].x - vertices[0].x, vertices[2].y - vertices[0].y, vertices[2].z - vertices[0].z };
	float3 ap = { P.x - vertices[0].x, P.y - vertices[0].y, P.z - vertices[0].z };
	float u;
	float v;
	float apac = dot3(ap, ac);
	float abab = dot3(ab, ab);
	float apab = dot3(ap, ab);
	float abac = dot3(ab, ac);
	float acac = dot3(ac, ac);
	float acab = dot3(ac, ab);
	u = (apac * abab - apab * abac) / (acac * abab - acab * abac);
	
	v = (apac * acab - apab * acac) / (abac * acab - abab * acac);
	float uv = u + v;
	if (u < 0 || v < 0 || uv > 1) {
		return false;
	}
	else
		return true;
}



__device__ inline bool issame(int3 A, int3 B) {
	if (A.x == B.x) {
		if (A.y == B.y && A.z == B.z)
			return true;
		else if (A.y == B.z && A.z == B.y)
			return true;
	}
	else if (A.x == B.y) {
		if (A.y == B.x && A.z == B.z)
			return true;
		else if (A.y == B.z && A.z == B.x)
			return true;
	}
	else if (A.x == B.z) {
		if (A.y == B.x && A.z == B.y)
			return true;
		else if (A.y == B.y && A.z == B.x)
			return true;
	}

	return false;
}

__global__ void compute_centroid_triangle_facet(int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch,
	float* facet_centroid, size_t facet_centroid_pitch) {

	int fidx = blockIdx.x * blockDim.x + threadIdx.x;
	if (fidx >= nbidx)
		return;

	// current facet ids
	int id1 = idx[fidx];
	int id2 = idx[fidx + idx_pitch];
	int id3 = idx[fidx + 2 * idx_pitch];

	// current facet centroid
	facet_centroid[fidx] =
		(vert[id1] + vert[id2] + vert[id3]) / 3.0f;
	facet_centroid[fidx + facet_centroid_pitch] =
		(vert[id1 + vert_pitch] + vert[id2 + vert_pitch] + vert[id3 + vert_pitch]) / 3.0f;
	facet_centroid[fidx + facet_centroid_pitch * 2] =
		(vert[id1 + 2 * vert_pitch] + vert[id2 + 2 * vert_pitch] + vert[id3 + 2 * vert_pitch]) / 3.0f;
}

__device__ int inverse(float *A, float *B, int length)
{
	int i, j, k;
	float d_max, d_temp;
	float mat_t[6][6]; //temp matrix
					   //save A matrix to t[n][n]中
	for (i = 0; i < length; ++i) {
		for (j = 0; j < length; ++j)
		{
			mat_t[i][j] = A[i*length + j];
		}
	}
	//Initialization B matrix as identity matrix
	for (i = 0; i < length; ++i)
	{
		for (j = 0; j < length; ++j)
		{
			B[i*length + j] = (i == j) ? (float)1 : 0;
		}
	}
	for (i = 0; i < length; ++i)
	{
		d_max = mat_t[i][i];
		k = i;
		for (j = i + 1; j < length; ++j)
		{
			if (fabs(mat_t[j][i]) > fabs(d_max))
			{
				d_max = mat_t[j][i];
				k = j;
			}
		}
		if (k != i)
		{
			for (j = 0; j < length; ++j)
			{
				d_temp = mat_t[i][j];
				mat_t[i][j] = mat_t[k][j];
				mat_t[k][j] = d_temp;
				d_temp = B[i*length + j];
				B[i*length + j] = B[k*length + j];
				B[k*length + j] = d_temp;
			}
		}
		if (mat_t[i][i] == 0)
		{
			//printf( "There is no inverse matrix!");
			return 0;
		}
		d_temp = mat_t[i][i];
		for (j = 0; j < length; ++j)
		{
			mat_t[i][j] = mat_t[i][j] / d_temp;
			B[i*length + j] = B[i*length + j] / d_temp;
		}
		for (j = 0; j < length; ++j)
		{
			if (j != i)
			{
				d_temp = mat_t[j][i];
				for (k = 0; k < length; ++k)
				{
					mat_t[j][k] = mat_t[j][k] - mat_t[i][k] * d_temp;
					B[j*length + k] = B[j*length + k] - B[i*length + k] * d_temp;
				}
			}
		}
	}
	return 1;
}
__device__ void compute_curvature_density(
	int seed, int nbpts, float* pts, size_t pts_pitch,
	float* pts_curvature, float* pts_density,
	int* pts_knn, size_t pts_knn_pitch){

	int m = 6, n = 6;
	float* mat = (float *)malloc(m * n * sizeof(float));
	float* mat_inverse = (float *)malloc(m * n * sizeof(float));
	float* bmat = (float *)malloc(m * sizeof(float));
	float a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
	float u = 0, v = 0;
	float E = 0, G = 0, F = 0, L = 0, M = 0, N = 0;

	for (int i = 0; i < m * n; ++i)
	{
		mat[i] = 0;
		mat_inverse[i] = 0;
	}
	for (int i = 0; i < m; ++i)
	{
		bmat[i] = 0;
	}
	for (int v = 1 - (pts_pitch == 0); v <= _K_ - (pts_pitch == 0); ++v)
	{
		int idx = pts_pitch ? seed + v * pts_knn_pitch : _K_ * seed + v;
		int z = pts_knn[idx];
		mat[0] += powf(pts[z], 4);
		mat[m] = mat[1] += powf(pts[z], 3) * pts[z + pts_pitch];
		mat[2 * m] = mat[2] += powf(pts[z] * pts[z + pts_pitch], 2);
		mat[3 * m] = mat[3] += powf(pts[z], 3);
		mat[4 * m] = mat[4] += powf(pts[z], 2) * pts[z + pts_pitch];
		mat[5 * m] = mat[5] += powf(pts[z], 2);
		mat[m + 1] += powf(pts[z] * pts[z + pts_pitch], 2);
		mat[m + 2] = mat[2 * m + 1] += powf(pts[z + pts_pitch], 3) * pts[z];
		mat[m + 3] = mat[3 * m + 1] += powf(pts[z], 2) * pts[z + pts_pitch];
		mat[m + 4] = mat[4 * m + 1] += powf(pts[z + pts_pitch], 2) * pts[z];
		mat[m + 5] = mat[5 * m + 1] += pts[z + pts_pitch] * pts[z];
		mat[2 * m + 2] += powf(pts[z + pts_pitch], 4);
		mat[2 * m + 3] = mat[3 * m + 2] += powf(pts[z + pts_pitch], 2) * pts[z];
		mat[2 * m + 4] = mat[4 * m + 2] += powf(pts[z + pts_pitch], 3);
		mat[2 * m + 5] = mat[5 * m + 2] += powf(pts[z + pts_pitch], 2);
		mat[3 * m + 3] += powf(pts[z], 2);
		mat[3 * m + 4] = mat[4 * m + 3] += pts[z + pts_pitch] * pts[z];
		mat[3 * m + 5] = mat[5 * m + 3] += pts[z];
		mat[4 * m + 4] += powf(pts[z + pts_pitch], 2);
		mat[4 * m + 5] = mat[5 * m + 4] += pts[z + pts_pitch];
		mat[5 * m + 5] += 1;

		bmat[0] += powf(pts[z], 2) * pts[z + 2 * pts_pitch];
		bmat[1] += pts[z] * pts[z + pts_pitch] * pts[z + 2 * pts_pitch];
		bmat[2] += powf(pts[z + pts_pitch], 2) * pts[z + 2 * pts_pitch];
		bmat[3] += pts[z] * pts[z + 2 * pts_pitch];
		bmat[4] += pts[z + pts_pitch] * pts[z + 2 * pts_pitch];
		bmat[5] += pts[z + 2 * pts_pitch];


		inverse(mat, mat_inverse, m);
		for (int i = 0; i < m; ++i)
		{
			a += mat_inverse[i] * bmat[i];
			b += mat_inverse[n + i] * bmat[i];
			c += mat_inverse[2 * n + i] * bmat[i];
			d += mat_inverse[3 * n + i] * bmat[i];
			e += mat_inverse[4 * n + i] * bmat[i];
			f += mat_inverse[5 * n + i] * bmat[i];
		}
	}
	u = 2 * a * pts[seed] + b * pts[seed + pts_pitch] + d;
	v = 2 * c * pts[seed + pts_pitch] + b * pts[seed] + e;
	E = 1 + u * u;
	F = u * v;
	G = 1 + v * v;
	float u_v = sqrtf(E + G - 1);
	L = (2 * a) / u_v;
	M = b / u_v;
	N = (2 * c) / u_v;
	float Gausscurvature = (L * N - M * M) / (E * G - F * F);
	float Meancurvature = (E * N - 2 * F * M + G * L) / (2 * E * G - 2 * F * F);
	float K1 = fabs(Meancurvature + sqrtf(Meancurvature * Meancurvature - Gausscurvature));
	float K2 = fabs(Meancurvature - sqrtf(Meancurvature * Meancurvature - Gausscurvature));
	K1 = max(K1, curvature_lower_bound);
	K2 = max(K2, curvature_lower_bound);
	pts_curvature[seed] = Gausscurvature;
	pts_density[seed] = K1 + K2;
	free(mat);
	free(mat_inverse);
	free(bmat);
	//printf("k1=%f\tk2=%f\n", K1, K2);
	//printf("pts_density[%d]=%f\n", seed, pts_density[seed]);
}
__global__ void compute_point_cloud_curvature_density_GPU(
	int nbpts, float* pts, size_t pts_pitch,
	float* pts_curvature, float* pts_density,
	int* pts_knn,  size_t pts_knn_pitch) {

	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	compute_curvature_density(seed, nbpts, pts, pts_pitch, pts_curvature, pts_density, pts_knn, pts_knn_pitch);
}

__device__ void compute_curvature_density_2(
	int seed, int nbpts, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch,
	float* pts_curvature, float* pts_density,
	int* pts_knn, size_t pts_knn_pitch) {

	float xi = pts_normal[seed], yi = pts_normal[seed + pts_normal_pitch], zi = pts_normal[seed + 2 * pts_normal_pitch];
	float di = sqrtf(xi * xi + yi * yi + zi * zi);
	float angle = 0;
	float xj, yj, zj, a;
	int n = 0;
	for (int v = 1 - (pts_pitch == 0); v <= _K_ - (pts_pitch == 0); ++v)
	{
		int idx = pts_pitch ? seed + v * pts_knn_pitch : _K_ * seed + v;
		int z = pts_knn[idx];
		if ((pts[seed] - pts[z])*(pts[seed] - pts[z]) + 
			(pts[seed + pts_pitch] - pts[z + pts_pitch])*(pts[seed + pts_pitch] - pts[z + pts_pitch]) +
			(pts[seed + 2 * pts_pitch] - pts[z + 2 * pts_pitch])*(pts[seed + 2 * pts_pitch] - pts[z + 2 * pts_pitch]) 
			< normal_radius)
		{
			xj = pts_normal[z];
			yj = pts_normal[z + pts_normal_pitch];
			zj = pts_normal[z + 2 * pts_normal_pitch];
			float dj = sqrtf(xj * xj + yj * yj + zj * zj);
			if(di > 0 && dj > 0 && di * dj > 0)
			a = acosf((xi * xj + yi * yj + zi * zj) / (di * dj)) * (180 / PI);
			if (a >= 0) angle += a;
			else angle -= a;
		}
		else
		{
			n++;
		}
	}
	//printf("n=%d\n", n);
	if (angle != 0) angle = angle / (_K_ - n);
	angle = min(max(angle, angle_lower_bound), angle_upper_bound);
	//pts_density[seed] = angle;
	pts_density[seed] = (angle * angle) / 90;
	//if(seed==1000) printf("pts_density[%d]=%f\n", seed, pts_density[seed]);
}
__global__ void compute_point_cloud_curvature_density_GPU_2(
	int nbpts, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch,
	float* pts_curvature, float* pts_density,
	int* pts_knn, size_t pts_knn_pitch) {

	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	compute_curvature_density_2(seed, nbpts, pts, pts_pitch, pts_normal, pts_normal_pitch, pts_curvature, pts_density, pts_knn, pts_knn_pitch);
}

__device__ void compute_curvature_density_3(
	int seed, int nbpts, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch,
	float* pts_curvature, float* pts_density,
	int* pts_knn, size_t pts_knn_pitch) {

	float xi = pts_normal[seed], yi = pts_normal[seed + pts_normal_pitch], zi = pts_normal[seed + 2 * pts_normal_pitch];
	float K = 0, k, d, angle_a, angle_b;
	float xj, yj, zj;
	int n = 0;
	for (int v = 1 - (pts_pitch == 0); v <= _K_ - (pts_pitch == 0); ++v)
	{
		int idx = pts_pitch ? seed + v * pts_knn_pitch : _K_ * seed + v;
		int z = pts_knn[idx];
		d = (pts[seed] - pts[z])*(pts[seed] - pts[z]) +
			(pts[seed + pts_pitch] - pts[z + pts_pitch])*(pts[seed + pts_pitch] - pts[z + pts_pitch]) +
			(pts[seed + 2 * pts_pitch] - pts[z + 2 * pts_pitch])*(pts[seed + 2 * pts_pitch] - pts[z + 2 * pts_pitch]);
		if (d < normal_radius)
		{
			xj = pts_normal[z];
			yj = pts_normal[z + pts_normal_pitch];
			zj = pts_normal[z + 2 * pts_normal_pitch];
			angle_a = acosf((xi * xj + yi * yj + zi * zj) / (sqrtf(xi * xi + yi * yi + zi * zi) * sqrtf(xj * xj + yj * yj + zj * zj))) * (180 / PI);
			angle_b = (180 - angle_a) / 2;
			k = sinf(angle_a) / (d*sinf(angle_b));
			K += k;
		}
		else
		{
			n++;
		}
	}
	//printf("n=%d\n", n);
	if (K != 0) K = K / (_K_ - n);
	K = min(max(K, curvature_lower_bound), curvature_upper_bound);
	pts_density[seed] = K;
	//if(seed==1000) printf("pts_density[%d]=%f\n", seed, pts_density[seed]);
}
__global__ void compute_point_cloud_curvature_density_GPU_3(
	int nbpts, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch,
	float* pts_curvature, float* pts_density,
	int* pts_knn, size_t pts_knn_pitch) {

	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	compute_curvature_density_3(seed, nbpts, pts, pts_pitch, pts_normal, pts_normal_pitch, pts_curvature, pts_density, pts_knn, pts_knn_pitch);
}

__device__ void compute_ave_density(
	int seed, int nbpts,
	float* pts_density, float* pts_density_2,
	int* pts_knn, size_t pts_knn_pitch) {

	int K = 9;
	float density = 0;
	for (int v = 0; v <= K; ++v)
	{
		int idx = seed + v * pts_knn_pitch;
		int z = pts_knn[idx];
		density += pts_density[z];
	}
	density /= (K + 1);
	pts_density_2[seed] = density;

}

__global__ void compute_point_cloud_ave_density_GPU(
	int nbpts, float* pts_density, float* pts_density_2,
	int* pts_knn, size_t pts_knn_pitch) {

	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	compute_ave_density(seed, nbpts, pts_density, pts_density_2, pts_knn, pts_knn_pitch);
}

__device__ void compute_octagon_boundingbox(float* x, float* y, float* z, int p_seed, float* p_pts, size_t pitch,
	float* normal, size_t normal_pitch, int* pts_knn, size_t pts_knn_pitch, float angle)
{
	float x0 = p_pts[p_seed], y0 = p_pts[p_seed + pitch], z0 = p_pts[p_seed + 2 * pitch];
	float a = normal[p_seed], b = normal[p_seed + normal_pitch], c = normal[p_seed + 2 * normal_pitch];


	float dis, d = 0;
	int octagon_nb;
	if (angle > 30)
	{
		octagon_nb = octagon_nb3;
	}
	else if (angle > 20)
	{
		octagon_nb = octagon_nb2;
	}
	else
	{
		octagon_nb = octagon_nb1;
	}

	for (int v = 1; v < (octagon_nb + 1); ++v)
	{
		int idx = p_seed + v * pts_knn_pitch;
		int z = pts_knn[idx];

		dis = sqrtf((x0 - p_pts[z]) * (x0 - p_pts[z])
			+ (y0 - p_pts[z + pitch]) * (y0 - p_pts[z + pitch])
			+ (z0 - p_pts[z + 2 * pitch]) * (z0 - p_pts[z + 2 * pitch]));
		if (dis > 0) d += dis;
	}
	d /= octagon_nb;

	y[0] = y0, y[4] = y0;
	float value = sqrtf(a*a + c * c);
	if (c > 0)
	{
		x[0] = x0 + (c * d) / value;
		z[0] = z0 - (a * d) / value;
		x[4] = x0 - (c * d) / value;
		z[4] = z0 + (a * d) / value;
	}
	else
	{
		x[0] = x0 - (c * d) / value;
		z[0] = z0 + (a * d) / value;
		x[4] = x0 + (c * d) / value;
		z[4] = z0 - (a * d) / value;
	}
	float k = x[0] - x0, n = y[0] - y0, m = z[0] - z0;
	value = sqrtf((m * b - c * n) * (m * b - c * n) + (c * k - m * a) * (c * k - m * a) + (a * n - b * k) * (a * n - b * k));
	if ((c * k - m * a) > 0)
	{
		y[2] = y0 - ((c * k - m * a) * d) / value;
		y[6] = y0 + ((c * k - m * a) * d) / value;
		x[2] = x0 - ((m * b - c * n) * d) / value;
		x[6] = x0 + ((m * b - c * n) * d) / value;
		z[2] = z0 - ((a * n - b * k) * d) / value;
		z[6] = z0 + ((a * n - b * k) * d) / value;
	}
	else
	{
		y[2] = y0 + ((c * k - m * a) * d) / value;
		y[6] = y0 - ((c * k - m * a) * d) / value;
		x[2] = x0 + ((m * b - c * n) * d) / value;
		x[6] = x0 - ((m * b - c * n) * d) / value;
		z[2] = z0 + ((a * n - b * k) * d) / value;
		z[6] = z0 - ((a * n - b * k) * d) / value;
	}
	k = x[0] - x[6], n = y[0] - y[6], m = z[0] - z[6];
	value = sqrtf((m * b - c * n) * (m * b - c * n) + (c * k - m * a) * (c * k - m * a) + (a * n - b * k) * (a * n - b * k));
	if ((c * k - m * a) > 0)
	{
		y[3] = y0 - ((c * k - m * a) * d) / value;
		y[7] = y0 + ((c * k - m * a) * d) / value;
		x[3] = x0 - ((m * b - c * n) * d) / value;
		x[7] = x0 + ((m * b - c * n) * d) / value;
		z[3] = z0 - ((a * n - b * k) * d) / value;
		z[7] = z0 + ((a * n - b * k) * d) / value;
	}
	else
	{
		y[3] = y0 + ((c * k - m * a) * d) / value;
		y[7] = y0 - ((c * k - m * a) * d) / value;
		x[3] = x0 + ((m * b - c * n) * d) / value;
		x[7] = x0 - ((m * b - c * n) * d) / value;
		z[3] = z0 + ((a * n - b * k) * d) / value;
		z[7] = z0 - ((a * n - b * k) * d) / value;
	}
	k = x[0] - x[2], n = y[0] - y[2], m = z[0] - z[2];
	value = sqrtf((m * b - c * n) * (m * b - c * n) + (c * k - m * a) * (c * k - m * a) + (a * n - b * k) * (a * n - b * k));
	if ((c * k - m * a) > 0)
	{
		y[1] = y0 - ((c * k - m * a) * d) / value;
		y[5] = y0 + ((c * k - m * a) * d) / value;
		x[1] = x0 - ((m * b - c * n) * d) / value;
		x[5] = x0 + ((m * b - c * n) * d) / value;
		z[1] = z0 - ((a * n - b * k) * d) / value;
		z[5] = z0 + ((a * n - b * k) * d) / value;
	}
	else
	{
		y[1] = y0 + ((c * k - m * a) * d) / value;
		y[5] = y0 - ((c * k - m * a) * d) / value;
		x[1] = x0 + ((m * b - c * n) * d) / value;
		x[5] = x0 - ((m * b - c * n) * d) / value;
		z[1] = z0 + ((a * n - b * k) * d) / value;
		z[5] = z0 - ((a * n - b * k) * d) / value;
	}

	/*for (int i = 0; i < 8; ++i)
	{
		printf("value = %f, value = %f, d = %f\n", a*(x[i]-x0)+b*(y[i]-y0)+c*(z[i]-z0), sqrtf((x[i] - x0)*(x[i] - x0)+ (y[i] - y0)*(y[i] - y0)+ (z[i] - z0)*(z[i] - z0)), d);
	}*/
}

__device__ void compute_voro_cell(
	float* pts, size_t pts_pitch, float* pts_weights,
	int* pts_knn, size_t pts_knn_pitch,
	float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density,
	int seed, VoronoiCell& vc, bool flag) {


	//create BBox
	ConvexCell cc(seed, pts, pts_pitch, &vc.status, pts_weights);

	// pre clip
	float angle = sqrtf(pts_density[seed]);
	//printf("angle=%f\n", angle);

	if (flag)
	{
		float x[8], y[8], z[8];
		//compute_octagon_boundingbox(x, y, z, seed, pts_cur_facets_id, pts, pts_pitch, facets_normal, facets_normal_pitch, pp_knn, pp_knn_pitch, angle);

		compute_octagon_boundingbox(x, y, z, seed, pts, pts_pitch, pts_normal, pts_normal_pitch, pts_knn, pts_knn_pitch, angle);
		for (int i = 0; i < 8; ++i)
		{
			float4 site = make_float4(x[i], y[i], z[i], 1);
			float4 dir = minus4(cc.voro_seed, site);
			float dot = dot3(site, dir);
			float4 eqn = make_float4(dir.x, dir.y, dir.z, -dot);
			cc.clip_by_plane(eqn, seed);
		}
	}


	//float shadowx = pts[seed]
	//	+ _SHADOW_DIS_ * pts_normal[seed];
	//float shadowy = pts[seed + pts_pitch]
	//	+ _SHADOW_DIS_ * pts_normal[seed + pts_normal_pitch];
	//float shadowz = pts[seed + 2 * pts_pitch]
	//	+ _SHADOW_DIS_ * pts_normal[seed + 2 * pts_normal_pitch];

	int pts_cur_facets_id = vertices_to_facets[seed];  // 找到当前点所对应的原始三角面片

	float shadowx = pts[seed]
		+ _SHADOW_DIS_ * facets_normal[pts_cur_facets_id]; 

	float shadowy = pts[seed + pts_pitch]
		+ _SHADOW_DIS_ * facets_normal[pts_cur_facets_id + facets_normal_pitch];

	float shadowz = pts[seed + 2 * pts_pitch]
		+ _SHADOW_DIS_ * facets_normal[pts_cur_facets_id + 2 * facets_normal_pitch];

	float4 shadow_site = { shadowx, shadowy, shadowz, 1 };
	float4 dir = minus4(cc.voro_seed, shadow_site);
	float4 site_in = plus4(cc.voro_seed, mul3(6.0f, dir));
	float4 site_out = plus4(cc.voro_seed, mul3(-6.0f, dir));

	// pre site out clip
	float4 dir_out = minus4(cc.voro_seed, site_out);
	float dot_out = dot3(site_out, dir_out);
	float4 eqn_out = make_float4(dir_out.x, dir_out.y, dir_out.z, -dot_out);
	cc.clip_by_plane(eqn_out, seed);

	// pre site in clip
	float4 dir_in = minus4(cc.voro_seed, site_in);
	float dot_in = dot3(site_in, dir_in);
	float4 eqn_in = make_float4(dir_in.x, dir_in.y, dir_in.z, -dot_in);
	cc.clip_by_plane(eqn_in, seed);

	float di, dj;
	float xi = pts_normal[seed], yi = pts_normal[seed + pts_normal_pitch], zi = pts_normal[seed + 2 * pts_normal_pitch];
	di = sqrtf(xi * xi + yi * yi + zi * zi);

	float dis = 0;
	for (int v = 1 - (pts_pitch == 0); v <= _K_ - (pts_pitch == 0); ++v)
	{
		int idx = pts_pitch ? seed + v * pts_knn_pitch : _K_ * seed + v;
		int z = pts_knn[idx];
		float xj = pts_normal[z], yj = pts_normal[z + pts_normal_pitch], zj = pts_normal[z + 2 * pts_normal_pitch];
		dj = sqrtf(xj * xj + yj * yj + zj * zj);
		if (di > 0 && dj > 0 && (di * dj) > 0)
		{
			float a = acosf((xi * xj + yi * yj + zi * zj) / (di * dj)) * (180 / PI);
			if (a > 135) continue;

			cc.clip_by_plane(z, seed);
			if (cc.is_security_radius_reached(cc.point_from_index(z), dis)) {
				break;
			}
			if (vc.status != success) {
				//printf("status=%d     seed == %d \n", vc.status, seed);
				return;
			}
		}
	}

	// check security radius
	int last_idx = pts_pitch ? seed + _K_ * pts_knn_pitch : _K_ * (seed + 1) - 1;
	if (!cc.is_security_radius_reached(cc.point_from_index(pts_knn[last_idx]), dis)) {
		vc.status = security_radius_not_reached;
	}
	vc.dis = dis;
	vc.nb_t = cc.nb_t;
	vc.nb_v = cc.nb_v;
	FOR(i, cc.nb_t)
		vc.tr[i] = tr(i);
	FOR(i, cc.nb_v)
		vc.clip[i] = clip(i);
	FOR(i, cc.nb_v)
		vc.neig[i] = neig(i);
	vc.voro_seed = cc.voro_seed;
	vc.voro_id = cc.voro_id;
	
}

__global__ void voro_cell_test_GPU_param(
	int nbpts, float* pts, size_t pts_pitch, float* pts_weights, int* pts_knn, size_t pts_knn_pitch,
	float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density, VoronoiCell* voronoi_cells, bool flag) {

	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;
	compute_voro_cell(pts, pts_pitch, pts_weights, pts_knn, pts_knn_pitch, facets_normal, facets_normal_pitch, vertices_to_facets, pts_normal,  pts_normal_pitch, pts_density, seed, voronoi_cells[seed], flag);
}

__device__ void post_processing_for_rpf_GPU(int seed, float* facets_normal, size_t facets_normal_pitch, int pts_cur_facets_id, ConvexCell& cc, float3 facet_pt, RestrictedPowerFace& rpf) {

	float pts_cur_facet_x = facets_normal[pts_cur_facets_id];
	float pts_cur_facet_y = facets_normal[pts_cur_facets_id + facets_normal_pitch];
	float pts_cur_facet_z = facets_normal[pts_cur_facets_id + 2 * facets_normal_pitch];
	
	float shadowx = facet_pt.x
		+ _SHADOW_DIS_ * pts_cur_facet_x;
	float shadowy = facet_pt.y
		+ _SHADOW_DIS_ * pts_cur_facet_y;
	float shadowz = facet_pt.z
		+ _SHADOW_DIS_ * pts_cur_facet_z;

	float3 B = { shadowx, shadowy, shadowz};
	float3 dir = minus3(facet_pt, B);
	float dot = dot3(facet_pt, dir);

	float4 eqn = make_float4(dir.x, dir.y, dir.z, -dot);
	/*if (seed == 2027) {
		printf("before v %f %f %f %d \n", cc.voro_seed.x, cc.voro_seed.y, cc.voro_seed.z, cc.nb_t);
	}*/
	cc.clip_by_plane(eqn, seed);  
	/*if (seed == 2027) {
		printf("after v %f %f %f %d \n", cc.voro_seed.x, cc.voro_seed.y, cc.voro_seed.z, cc.nb_t);
	}*/

	rpf.nb_vert = 0;
	rpf.rpf_id = seed;

	int nb_t = cc.nb_t - 1;
	while (nb_t >= 0) {
		uchar3 v_tri = tr(nb_t);
		if (v_tri.x == (cc.nb_v - 1) || v_tri.y == (cc.nb_v - 1) || v_tri.z == (cc.nb_v - 1)) {
			float4 pt = cc.compute_triangle_point(v_tri);
			// save vertex
			rpf_vert(rpf.nb_vert) = make_float3(pt.x, pt.y, pt.z);
			rpf_neig(rpf.nb_vert) = make_int2(neig(v_tri.y), neig(v_tri.z));
			rpf.nb_vert++;
		}
		nb_t--;
	}
		FOR(j, rpf.nb_vert) {
			rpf.rpf_vert[j] = rpf_vert(j);
			rpf.rpf_neig[j] = rpf_neig(j);  // 保留一下切面
		}
	}


__device__ bool is_cur_surface_area_enough(float3 ver_a, float3 ver_b, float3 ver_c) {
	float3 AB = { ver_b.x - ver_a.x, ver_b.y - ver_a.y, ver_b.z - ver_a.z };
		float3 AC = { ver_c.x - ver_a.x, ver_c.y - ver_a.y, ver_c.z - ver_a.z };
		float3 result;
		result.x = AB.y * AC.z - AB.z * AC.y;
		result.y = AB.z * AC.x - AB.x * AC.z;
		result.z = AB.x * AC.y - AB.y * AC.x;
		float area = 0.5 * sqrt(result.x * result.x + result.y * result.y + result.z * result.z);

		if (area < 1) {
			return 0;
		}
		return 1;
}


__device__ void is_need_to_clip(int seed, float* pts, int pts_pitch, int pts_cur_facets_id, int* idx, size_t idx_pitch, int* facet, int* fsize,
	float* facets_normal, size_t facets_normal_pitch, float* vert,	size_t vert_pitch, 	int &neigh_id, 
	float3& facet_pt, float* facet_centroid, size_t facet_centroid_pitch, int nbfacets, float cover_dis) {

	float pts_cur_facet_x = facets_normal[pts_cur_facets_id];
	float pts_cur_facet_y = facets_normal[pts_cur_facets_id + facets_normal_pitch];
	float pts_cur_facet_z = facets_normal[pts_cur_facets_id + 2 * facets_normal_pitch];

	float d_cur_facet = sqrtf(pts_cur_facet_x * pts_cur_facet_x + pts_cur_facet_y * pts_cur_facet_y + pts_cur_facet_z * pts_cur_facet_z);

	int neigh_vdx[600] = {-1};
	int neigh_vdx_nb = 0;

	float max_score = 100000000;

	for (int i = 0; i < 3; i++) {
		int vert_dx = idx[pts_cur_facets_id + i * idx_pitch]; // 根据原始三角面的id找到对应的三个点的vid
		int begin = vert_dx - 1;
		int neigh_face_dx_begin = fsize[begin]; // 根据点的id找这个点所有相连的面的id
		int neigh_face_dx_end = fsize[vert_dx];

		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
			int fdx = facet[ndx];

			if (fdx == pts_cur_facets_id) {
				continue;
			}

			for (int nei_id = 0; nei_id < 3; nei_id++) {
				neigh_vdx[neigh_vdx_nb] = idx[fdx + nei_id * idx_pitch]; // 邻居面的 vert
				neigh_vdx_nb++;
			}
		}
	}

	for (int i = 0; i < neigh_vdx_nb; i++) {
		int vert_dx = neigh_vdx[i];
		int neigh_face_dx_begin = 0;
		int neigh_face_dx_end = fsize[0];
		if (vert_dx > 0) {
			neigh_face_dx_begin = fsize[vert_dx - 1]; // 根据点的id找这个点所有相连的面的id
			neigh_face_dx_end = fsize[vert_dx];
		}

		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
			int fdx = facet[ndx];

			if (fdx == pts_cur_facets_id) {
				continue;
			}

			int nei_vdx[3];
			for (int nei_id = 0; nei_id < 3; nei_id++) {
				nei_vdx[nei_id] = idx[fdx + nei_id * idx_pitch];  // 根据面的id找到当前面上的三角顶点
			}

			float3 vertices[3];
			for (int nei_id = 0; nei_id < 3; nei_id++) {
				int nei_vdx_id = nei_vdx[nei_id];
				vertices[nei_id] = { vert[nei_vdx_id], vert[nei_vdx_id + vert_pitch], vert[nei_vdx_id + 2 * vert_pitch] };
			}

			//求当前面的面积，如果面积太小，就不用这个面了
			if (is_cur_surface_area_enough(vertices[0], vertices[1], vertices[2]) == 0) {
				continue;
			}

			float3 neigh_center = make_float3(facet_centroid[fdx],
				facet_centroid[fdx + facet_centroid_pitch],
				facet_centroid[fdx + 2 * facet_centroid_pitch]);

			float neighfacet_x = facets_normal[fdx];
			float neighfacet_y = facets_normal[fdx + facets_normal_pitch];
			float neighfacet_z = facets_normal[fdx + 2 * facets_normal_pitch];

			float d_nei_facet_x = neighfacet_x * neighfacet_x;
			float d_nei_facet_y = neighfacet_y * neighfacet_y;
			float d_nei_facet_z = neighfacet_z * neighfacet_z;

			float d_nei_facet = sqrtf(neighfacet_x * neighfacet_x + neighfacet_y * neighfacet_y + neighfacet_z * neighfacet_z);

			if (d_cur_facet > 0 && d_nei_facet > 0 && d_cur_facet * d_nei_facet > 0) {
				/*float a = abs((pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet));
				if (a < one_clip) {*/
				float a = (pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet);
				if (a < 0.7) {
					float3 pts_xyz = make_float3(pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);  // 算距离 要用采样点 因为是距离点近 不是距离当前所在的面近
					float3 diff = minus3(neigh_center, pts_xyz);
					float d2 = dot3(diff, diff); // TODO safe to put dot4 here, diff.w = 0
					float score = a + d2 / cover_dis;

					if (score < max_score) {
						max_score = score;
						neigh_id = fdx;
						facet_pt = make_float3(neigh_center.x, neigh_center.y, neigh_center.z);
					}
				}
			}
		}
	}
}

__device__ void is_need_to_clip_th(int seed, float* pts, int pts_pitch, int pts_cur_facets_id, int* idx, size_t idx_pitch,
	int* facet, int* fsize, float* facets_normal, size_t facets_normal_pitch,
	float* vert, size_t vert_pitch,	int& neigh_id, float3& facet_pt, int& th_neigh_id, 
	float3& th_facet_pt, float* facet_centroid, size_t facet_centroid_pitch, float cover_dis) {

	float3 pts_xyz = make_float3(pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);

	float pts_cur_facet_x = facets_normal[pts_cur_facets_id];
	float pts_cur_facet_y = facets_normal[pts_cur_facets_id + facets_normal_pitch];
	float pts_cur_facet_z = facets_normal[pts_cur_facets_id + 2 * facets_normal_pitch];
	float d_cur_facet = sqrtf(pts_cur_facet_x * pts_cur_facet_x + pts_cur_facet_y * pts_cur_facet_y + pts_cur_facet_z * pts_cur_facet_z);

	float neighfacet1_x = facets_normal[neigh_id];
	float neighfacet1_y = facets_normal[neigh_id + facets_normal_pitch];
	float neighfacet1_z = facets_normal[neigh_id + 2 * facets_normal_pitch];
	float d_nei1_facet = sqrtf(neighfacet1_x * neighfacet1_x + neighfacet1_y * neighfacet1_y + neighfacet1_z * neighfacet1_z);
	float3 neigh1_center = make_float3(	facet_centroid[neigh_id], 
										facet_centroid[neigh_id + facet_centroid_pitch], 
										facet_centroid[neigh_id + 2 * facet_centroid_pitch]);
	float3 diff = minus3(neigh1_center, pts_xyz);
	float d2 = dot3(diff, diff);
	//float a = abs((neighfacet1_x * pts_cur_facet_x + neighfacet1_y * pts_cur_facet_y + neighfacet1_z * pts_cur_facet_z) / (d_nei1_facet * d_cur_facet)); // 原始面 和  邻近面1 的夹角
	float a = (neighfacet1_x * pts_cur_facet_x + neighfacet1_y * pts_cur_facet_y + neighfacet1_z * pts_cur_facet_z) / (d_nei1_facet * d_cur_facet); // 原始面 和  邻近面1 的夹角
	if (a > 0.7) {
	//if (a > two_clip) {
		return; // 第一刀 和 第二刀 夹角 不符合要求 直接返回
	}

	int neigh_vdx[900] = { -1 };
	int neigh_vdx_nb = 0;

	for (int i = 0; i < 3; i++) {
		int vert_dx = idx[pts_cur_facets_id + i * idx_pitch]; // 根据原始三角面的id找到对应的三个点的id
		int neigh_face_dx_begin = 0;
		int neigh_face_dx_end = fsize[0];

		if (vert_dx > 0) {
			neigh_face_dx_begin = fsize[vert_dx - 1]; // 根据点的id找这个点所有相连的面的id
			neigh_face_dx_end = fsize[vert_dx];
		}

		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
			if (facet[ndx] == pts_cur_facets_id) {
				continue;
			}

			int fdx = facet[ndx];

			for (int nei_id = 0; nei_id < 3; nei_id++) {
				neigh_vdx[neigh_vdx_nb] = idx[fdx + nei_id * idx_pitch]; // 邻居面的 vert
				neigh_vdx_nb++;
			}
		}
	}

	float max_score = 1000000;
	float max_score_md = 1000000;

	for (int i = 0; i < neigh_vdx_nb; i++) {
		int vert_dx = neigh_vdx[i];
		int neigh_face_dx_begin = fsize[vert_dx - 1]; // 根据点的id找这个点所有相连的面的id
		int neigh_face_dx_end = fsize[vert_dx];

		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
			int fdx = facet[ndx];
			if (fdx == pts_cur_facets_id || fdx == neigh_id) {
				continue;
			}
			int nei_vdx = idx[fdx];
			int nei_vdx2 = idx[fdx + idx_pitch];
			int nei_vdx3 = idx[fdx + 2 * idx_pitch];

			float3 vertices[3];
			vertices[0] = { vert[nei_vdx], vert[nei_vdx + vert_pitch], vert[nei_vdx + 2 * vert_pitch] };
			vertices[1] = { vert[nei_vdx2], vert[nei_vdx2 + vert_pitch], vert[nei_vdx2 + 2 * vert_pitch] };
			vertices[2] = { vert[nei_vdx3], vert[nei_vdx3 + vert_pitch], vert[nei_vdx3 + 2 * vert_pitch] };

			//求当前面的面积，如果面积太小，就不用这个面了
			if (is_cur_surface_area_enough(vertices[0], vertices[1], vertices[2]) == 0) {
				continue;
			}

			float neighfacet_x = facets_normal[fdx];
			float neighfacet_y = facets_normal[fdx + facets_normal_pitch];
			float neighfacet_z = facets_normal[fdx + 2 * facets_normal_pitch];

			float d_nei_facet = sqrtf(neighfacet_x * neighfacet_x + neighfacet_y * neighfacet_y + neighfacet_z * neighfacet_z);

			if (d_nei_facet > 0 && d_nei1_facet * d_cur_facet && d_nei1_facet * d_nei_facet > 0) {
				
				//float b = abs((neighfacet1_x * neighfacet_x + neighfacet1_y * neighfacet_y + neighfacet1_z * neighfacet_z) / (d_nei1_facet * d_nei_facet));      // 邻近面1 和  邻近面2 的夹角
				//if (b > two_clip) {
				float b = (neighfacet1_x * neighfacet_x + neighfacet1_y * neighfacet_y + neighfacet1_z * neighfacet_z) / (d_nei1_facet * d_nei_facet);      // 邻近面1 和  邻近面2 的夹角
				if (b > 0.6) {
					continue;
				}

			/*	float c = abs((pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet)); 
				if (c > two_clip) {*/
				float c = (pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet);

				if (c > 0.6) {
					continue;
				}

				float3 neigh_center = make_float3(	facet_centroid[fdx],
													facet_centroid[fdx + facet_centroid_pitch],
													facet_centroid[fdx + 2 * facet_centroid_pitch]);

				diff = minus3(neigh_center, pts_xyz);
				float d4 = dot3(diff, diff);

				float score_md = c + d4 / cover_dis;

				if (score_md < max_score_md) {
					diff = minus3(neigh_center, neigh1_center);
					max_score_md = score_md;
					float d3 = dot3(diff, diff);
					float score = a + d2 / cover_dis + b + d3 / cover_dis + c + d4 / cover_dis;
					if (score < max_score) {
						max_score = score;
						th_neigh_id = fdx;
						th_facet_pt = make_float3(neigh_center.x, neigh_center.y, neigh_center.z);
					}
				}
			}
		}
	}
}


//__device__ void is_need_to_clip(int seed, float* pts, int pts_pitch, int pts_cur_facets_id, int* idx, size_t idx_pitch, int* facet, int* fsize,
//	float* facets_normal, size_t facets_normal_pitch, float* vert, size_t vert_pitch, int& neigh_id,
//	float3& facet_pt, float* facet_centroid, size_t facet_centroid_pitch, int nbfacets, float cover_dis) {
//
//	float pts_cur_facet_x = facets_normal[pts_cur_facets_id];
//	float pts_cur_facet_y = facets_normal[pts_cur_facets_id + facets_normal_pitch];
//	float pts_cur_facet_z = facets_normal[pts_cur_facets_id + 2 * facets_normal_pitch];
//
//	float d_cur_facet = sqrtf(pts_cur_facet_x * pts_cur_facet_x + pts_cur_facet_y * pts_cur_facet_y + pts_cur_facet_z * pts_cur_facet_z);
//
//	int neigh_vdx[600] = { -1 };
//	int neigh_vdx_nb = 0;
//
//	float max_score = 100000000;
//
//	for (int i = 0; i < 3; i++) {
//		int vert_dx = idx[pts_cur_facets_id + i * idx_pitch]; // 根据原始三角面的id找到对应的三个点的vid
//		int begin = vert_dx - 1;
//		int neigh_face_dx_begin = fsize[begin]; // 根据点的id找这个点所有相连的面的id
//		int neigh_face_dx_end = fsize[vert_dx];
//
//		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
//			int fdx = facet[ndx];
//
//			if (fdx == pts_cur_facets_id) {
//				continue;
//			}
//
//			for (int nei_id = 0; nei_id < 3; nei_id++) {
//				neigh_vdx[neigh_vdx_nb] = idx[fdx + nei_id * idx_pitch]; // 邻居面的 vert
//				neigh_vdx_nb++;
//			}
//		}
//	}
//	int temp = neigh_vdx_nb;
//	for (int i = 0; i < temp; i++) {
//		int vert_dx = neigh_vdx[i];
//		int neigh_face_dx_begin = 0;
//		int neigh_face_dx_end = fsize[0];
//
//		if (vert_dx > 0) {
//			neigh_face_dx_begin = fsize[vert_dx - 1]; // 根据点的id找这个点所有相连的面的id
//			neigh_face_dx_end = fsize[vert_dx];
//		}
//
//		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
//			int fdx = facet[ndx];
//
//			if (fdx == pts_cur_facets_id) {
//				continue;
//			}
//
//			for (int nei_id = 0; nei_id < 3; nei_id++) {
//				neigh_vdx[neigh_vdx_nb] = idx[fdx + nei_id * idx_pitch]; // 邻居面的 vert
//				neigh_vdx_nb++;
//			}
//		}
//
//	}
//
//	for (int i = 0; i < neigh_vdx_nb; i++) {
//		int vert_dx = neigh_vdx[i];
//		int neigh_face_dx_begin = 0;
//		int neigh_face_dx_end = fsize[0];
//
//		if (vert_dx > 0) {
//			neigh_face_dx_begin = fsize[vert_dx - 1]; // 根据点的id找这个点所有相连的面的id
//			neigh_face_dx_end = fsize[vert_dx];
//		}
//
//		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
//			int fdx = facet[ndx];
//
//			if (fdx == pts_cur_facets_id) {
//				continue;
//			}
//
//			int nei_vdx[3];
//			for (int nei_id = 0; nei_id < 3; nei_id++) {
//				nei_vdx[nei_id] = idx[fdx + nei_id * idx_pitch];  // 根据面的id找到当前面上的三角顶点
//			}
//
//			float3 vertices[3];
//			for (int nei_id = 0; nei_id < 3; nei_id++) {
//				int nei_vdx_id = nei_vdx[nei_id];
//				vertices[nei_id] = { vert[nei_vdx_id], vert[nei_vdx_id + vert_pitch], vert[nei_vdx_id + 2 * vert_pitch] };
//			}
//
//			//求当前面的面积，如果面积太小，就不用这个面了
//			if (is_cur_surface_area_enough(vertices[0], vertices[1], vertices[2]) == 0) {
//				continue;
//			}
//
//			float3 neigh_center = make_float3(facet_centroid[fdx],
//				facet_centroid[fdx + facet_centroid_pitch],
//				facet_centroid[fdx + 2 * facet_centroid_pitch]);
//
//			float neighfacet_x = facets_normal[fdx];
//			float neighfacet_y = facets_normal[fdx + facets_normal_pitch];
//			float neighfacet_z = facets_normal[fdx + 2 * facets_normal_pitch];
//
//			float d_nei_facet_x = neighfacet_x * neighfacet_x;
//			float d_nei_facet_y = neighfacet_y * neighfacet_y;
//			float d_nei_facet_z = neighfacet_z * neighfacet_z;
//
//			float d_nei_facet = sqrtf(neighfacet_x * neighfacet_x + neighfacet_y * neighfacet_y + neighfacet_z * neighfacet_z);
//
//			if (d_cur_facet > 0 && d_nei_facet > 0 && d_cur_facet * d_nei_facet > 0) {
//				/*float a = abs((pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet));
//				if (a < one_clip) {*/
//				float a = (pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet);
//				if (a < 0.7) {
//					float3 pts_xyz = make_float3(pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);  // 算距离 要用采样点 因为是距离点近 不是距离当前所在的面近
//					float3 diff = minus3(neigh_center, pts_xyz);
//					float d2 = dot3(diff, diff); // TODO safe to put dot4 here, diff.w = 0
//					float score = a + d2 / cover_dis;
//
//					if (score < max_score) {
//						max_score = score;
//						neigh_id = fdx;
//						facet_pt = make_float3(neigh_center.x, neigh_center.y, neigh_center.z);
//					}
//				}
//			}
//		}
//	}
//}
//
//__device__ void is_need_to_clip_th(int seed, float* pts, int pts_pitch, int pts_cur_facets_id, int* idx, size_t idx_pitch,
//	int* facet, int* fsize, float* facets_normal, size_t facets_normal_pitch,
//	float* vert, size_t vert_pitch, int& neigh_id, float3& facet_pt, int& th_neigh_id,
//	float3& th_facet_pt, float* facet_centroid, size_t facet_centroid_pitch, float cover_dis) {
//
//	float3 pts_xyz = make_float3(pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
//
//	float pts_cur_facet_x = facets_normal[pts_cur_facets_id];
//	float pts_cur_facet_y = facets_normal[pts_cur_facets_id + facets_normal_pitch];
//	float pts_cur_facet_z = facets_normal[pts_cur_facets_id + 2 * facets_normal_pitch];
//	float d_cur_facet = sqrtf(pts_cur_facet_x * pts_cur_facet_x + pts_cur_facet_y * pts_cur_facet_y + pts_cur_facet_z * pts_cur_facet_z);
//
//	float neighfacet1_x = facets_normal[neigh_id];
//	float neighfacet1_y = facets_normal[neigh_id + facets_normal_pitch];
//	float neighfacet1_z = facets_normal[neigh_id + 2 * facets_normal_pitch];
//	float d_nei1_facet = sqrtf(neighfacet1_x * neighfacet1_x + neighfacet1_y * neighfacet1_y + neighfacet1_z * neighfacet1_z);
//	float3 neigh1_center = make_float3(facet_centroid[neigh_id],
//		facet_centroid[neigh_id + facet_centroid_pitch],
//		facet_centroid[neigh_id + 2 * facet_centroid_pitch]);
//	float3 diff = minus3(neigh1_center, pts_xyz);
//	float d2 = dot3(diff, diff);
//	//float a = abs((neighfacet1_x * pts_cur_facet_x + neighfacet1_y * pts_cur_facet_y + neighfacet1_z * pts_cur_facet_z) / (d_nei1_facet * d_cur_facet)); // 原始面 和  邻近面1 的夹角
//	float a = (neighfacet1_x * pts_cur_facet_x + neighfacet1_y * pts_cur_facet_y + neighfacet1_z * pts_cur_facet_z) / (d_nei1_facet * d_cur_facet); // 原始面 和  邻近面1 的夹角
//	if (a > 0.7) {
//		//if (a > two_clip) {
//		return; // 第一刀 和 第二刀 夹角 不符合要求 直接返回
//	}
//
//	int neigh_vdx[900] = { -1 };
//	int neigh_vdx_nb = 0;
//
//	for (int i = 0; i < 3; i++) {
//		int vert_dx = idx[pts_cur_facets_id + i * idx_pitch]; // 根据原始三角面的id找到对应的三个点的id
//		int neigh_face_dx_begin = 0;
//		int neigh_face_dx_end = fsize[0];
//
//		if (vert_dx > 0) {
//			neigh_face_dx_begin = fsize[vert_dx - 1]; // 根据点的id找这个点所有相连的面的id
//			neigh_face_dx_end = fsize[vert_dx];
//		}
//
//		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
//			if (facet[ndx] == pts_cur_facets_id) {
//				continue;
//			}
//
//			int fdx = facet[ndx];
//
//			for (int nei_id = 0; nei_id < 3; nei_id++) {
//				neigh_vdx[neigh_vdx_nb] = idx[fdx + nei_id * idx_pitch]; // 邻居面的 vert
//				neigh_vdx_nb++;
//			}
//		}
//	}
//
//	float max_score = 1000000;
//	float max_score_md = 1000000;
//
//	for (int i = 0; i < neigh_vdx_nb; i++) {
//		int vert_dx = neigh_vdx[i];
//		int neigh_face_dx_begin = fsize[vert_dx - 1]; // 根据点的id找这个点所有相连的面的id
//		int neigh_face_dx_end = fsize[vert_dx];
//
//		for (int ndx = neigh_face_dx_begin; ndx < neigh_face_dx_end; ndx++) {
//			int fdx = facet[ndx];
//			if (fdx == pts_cur_facets_id || fdx == neigh_id) {
//				continue;
//			}
//			int nei_vdx = idx[fdx];
//			int nei_vdx2 = idx[fdx + idx_pitch];
//			int nei_vdx3 = idx[fdx + 2 * idx_pitch];
//
//			float3 vertices[3];
//			vertices[0] = { vert[nei_vdx], vert[nei_vdx + vert_pitch], vert[nei_vdx + 2 * vert_pitch] };
//			vertices[1] = { vert[nei_vdx2], vert[nei_vdx2 + vert_pitch], vert[nei_vdx2 + 2 * vert_pitch] };
//			vertices[2] = { vert[nei_vdx3], vert[nei_vdx3 + vert_pitch], vert[nei_vdx3 + 2 * vert_pitch] };
//
//			//求当前面的面积，如果面积太小，就不用这个面了
//			if (is_cur_surface_area_enough(vertices[0], vertices[1], vertices[2]) == 0) {
//				continue;
//			}
//
//			float neighfacet_x = facets_normal[fdx];
//			float neighfacet_y = facets_normal[fdx + facets_normal_pitch];
//			float neighfacet_z = facets_normal[fdx + 2 * facets_normal_pitch];
//
//			float d_nei_facet = sqrtf(neighfacet_x * neighfacet_x + neighfacet_y * neighfacet_y + neighfacet_z * neighfacet_z);
//
//			if (d_nei_facet > 0 && d_nei1_facet * d_cur_facet && d_nei1_facet * d_nei_facet > 0) {
//
//				//float b = abs((neighfacet1_x * neighfacet_x + neighfacet1_y * neighfacet_y + neighfacet1_z * neighfacet_z) / (d_nei1_facet * d_nei_facet));      // 邻近面1 和  邻近面2 的夹角
//				//if (b > two_clip) {
//				float b = (neighfacet1_x * neighfacet_x + neighfacet1_y * neighfacet_y + neighfacet1_z * neighfacet_z) / (d_nei1_facet * d_nei_facet);      // 邻近面1 和  邻近面2 的夹角
//				if (b > 0.6) {
//					continue;
//				}
//
//				/*	float c = abs((pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet));
//					if (c > two_clip) {*/
//				float c = (pts_cur_facet_x * neighfacet_x + pts_cur_facet_y * neighfacet_y + pts_cur_facet_z * neighfacet_z) / (d_cur_facet * d_nei_facet);
//
//				if (c > 0.6) {
//					continue;
//				}
//
//				float3 neigh_center = make_float3(facet_centroid[fdx],
//					facet_centroid[fdx + facet_centroid_pitch],
//					facet_centroid[fdx + 2 * facet_centroid_pitch]);
//
//				diff = minus3(neigh_center, pts_xyz);
//				float d4 = dot3(diff, diff);
//
//				float score_md = c + d4 / cover_dis;
//
//				if (score_md < max_score_md) {
//					diff = minus3(neigh_center, neigh1_center);
//					max_score_md = score_md;
//					float d3 = dot3(diff, diff);
//					float score = a + d2 / cover_dis + b + d3 / cover_dis + c + d4 / cover_dis;
//					if (score < max_score) {
//						max_score = score;
//						th_neigh_id = fdx;
//						th_facet_pt = make_float3(neigh_center.x, neigh_center.y, neigh_center.z);
//					}
//				}
//			}
//		}
//	}
//}


__device__ void is_in_concave(int seed, float3 cur_facet_pt, float3 facet_pt, int pts_cur_facets_id, int neigh_id, float* facets_normal, size_t facets_normal_pitch, int& is_concave) {

	float neighfacet_x = facets_normal[neigh_id];
	float neighfacet_y = facets_normal[neigh_id + facets_normal_pitch];
	float neighfacet_z = facets_normal[neigh_id + 2 * facets_normal_pitch];

	float neigh_shadowx = facet_pt.x + _SHADOW_DIS_ * neighfacet_x;
	float neigh_shadowy = facet_pt.y + _SHADOW_DIS_ * neighfacet_y;
	float neigh_shadowz = facet_pt.z + _SHADOW_DIS_ * neighfacet_z;

	float pts_cur_facet_x = facets_normal[pts_cur_facets_id];
	float pts_cur_facet_y = facets_normal[pts_cur_facets_id + facets_normal_pitch];
	float pts_cur_facet_z = facets_normal[pts_cur_facets_id + 2 * facets_normal_pitch];

	float shadowx = cur_facet_pt.x
		+ _SHADOW_DIS_ * pts_cur_facet_x;
	float shadowy = cur_facet_pt.y
		+ _SHADOW_DIS_ * pts_cur_facet_y;
	float shadowz = cur_facet_pt.z
		+ _SHADOW_DIS_ * pts_cur_facet_z;

	float pt_dis = sqrt((facet_pt.x - cur_facet_pt.x) * (facet_pt.x - cur_facet_pt.x) +
					(facet_pt.y - cur_facet_pt.y) * (facet_pt.y - cur_facet_pt.y) +
					(facet_pt.z - cur_facet_pt.z) * (facet_pt.z - cur_facet_pt.z));

	float shadow_dis = sqrt((neigh_shadowx - shadowx) * (neigh_shadowx - shadowx) +
		(neigh_shadowy - shadowy) * (neigh_shadowy - shadowy) +
		(neigh_shadowz - shadowz) * (neigh_shadowz - shadowz));

	if (shadow_dis < pt_dis) {
		is_concave = 1; // 是凹
	}
	else is_concave = 0;
}

__device__ void is_in_concave_th(int seed, float3 cur_facet_pt, float3 facet_pt, float3 th_facet_pt, int pts_cur_facets_id, int neigh_id, int th_neigh_id,
								float* facets_normal, size_t facets_normal_pitch, int& is_concave) {
	int sub_is_concave[3];
	is_in_concave(seed, cur_facet_pt, facet_pt, pts_cur_facets_id, neigh_id, facets_normal, facets_normal_pitch, sub_is_concave[0]); // a&&b
	is_in_concave(seed, cur_facet_pt, th_facet_pt, pts_cur_facets_id, th_neigh_id, facets_normal, facets_normal_pitch, sub_is_concave[1]); // a&&c
	is_in_concave(seed, facet_pt, th_facet_pt, neigh_id, th_neigh_id, facets_normal, facets_normal_pitch, sub_is_concave[2]); // b&&c
	
	if (sub_is_concave[0] == 1 && sub_is_concave[1] == 0 && sub_is_concave[2] == 0) { // 2: a凹b,a凸c,b凸c; 
		is_concave = 1;
	}
	else if (sub_is_concave[0] == 0 && sub_is_concave[1] == 1 && sub_is_concave[2] == 0) { // 3: a凸b,a凹c,b凸c; 
		is_concave = 2;
	}
	else if (sub_is_concave[0] == 0 && sub_is_concave[1] == 0 && sub_is_concave[2] == 1) { // 4: a凸b,a凸c,b凹c; 
		is_concave = 3;
	}
	else if (sub_is_concave[0] == 1 && sub_is_concave[1] == 1 && sub_is_concave[2] == 0) { // 5: a凹b,a凹c,b凸c; 
		is_concave = 4;
	}
	else if (sub_is_concave[0] == 0 && sub_is_concave[1] == 1 && sub_is_concave[2] == 1) { // 6: a凸b,a凹c,b凹c; 
		is_concave = 5;
	}
	else if (sub_is_concave[0] == 1 && sub_is_concave[1] == 0 && sub_is_concave[2] == 1) { // 7: a凹b,a凸c,b凹c; 
		is_concave = 6;
	}
	else if (sub_is_concave[0] == 1 && sub_is_concave[1] == 1 && sub_is_concave[2] == 1) { // 8: a凹b,a凹c,b凹c;
		is_concave = 7;
	}
	else is_concave = 0; // 1: a凸b,a凸c,b凸c;
}

__device__ void FindSurface(int seed, AllRestrictedPowerFaces* all_rpfs, int length, ConvexCell cc) {
	
		for (int th_clip = length; th_clip > 1; th_clip--) {
			int clip_id = length - th_clip;
			int convex_nb_vert = 0;
			int nb_t = cc.nb_t - 1;
			while (nb_t >= 0) {
				uchar3 v_tri = tr(nb_t);
				if (v_tri.x == (cc.nb_v - th_clip) || v_tri.y == (cc.nb_v - th_clip) || v_tri.z == (cc.nb_v - th_clip)) { // 从第一刀的面开始找面的顶点
					float4 pt = cc.compute_triangle_point(v_tri);
					// save vertex
					rpf_vert(convex_nb_vert) = make_float3(pt.x, pt.y, pt.z);
					rpf_neig(convex_nb_vert) = make_int2(neig(v_tri.y), neig(v_tri.z));
					convex_nb_vert++;
				}
				nb_t--;
			}

			all_rpfs[seed].rpf[clip_id].nb_vert = convex_nb_vert;
			FOR(j, convex_nb_vert) {
				all_rpfs[seed].rpf[clip_id].rpf_vert[j] = rpf_vert(j);
				all_rpfs[seed].rpf[clip_id].rpf_neig[j] = rpf_neig(j);
			}
		}
}

__device__ void CopyRpfs(RestrictedPowerFace& rpf_dst, RestrictedPowerFace rpf_src) {
	int nbvert = 0;
	FOR(i, rpf_src.nb_vert) {
		rpf_dst.rpf_vert[nbvert] = rpf_src.rpf_vert[i];
		nbvert++;
	}
	rpf_dst.nb_vert = nbvert;
}

__device__ void CopyRpf(RestrictedPowerFace& rpf_dst, RestrictedPowerFace rpf_src, int k, int& nbvert) {
	rpf_dst.rpf_vert[nbvert] = rpf_src.rpf_vert[k];
	rpf_dst.rpf_neig[nbvert] = rpf_src.rpf_neig[k];
	nbvert++;
}

__device__ void FindConcavePoint(float3 a, float3 b, int& is_concave_point) {
	if (a.x == b.x &&
		a.y == b.y &&
		a.z == b.z) {
		is_concave_point = 0;
	}
}

__device__ void FindConcaveSurface(int seed, RestrictedPowerFace rpf_src, RestrictedPowerFace& rpf_dst) {

	RestrictedPowerFace rpf_temp;
	int rpf_src_nb_vert = rpf_src.nb_vert;
	int convex_nb_vert = rpf_dst.nb_vert;
	int pre_nbvert = 0;
	FOR(k, rpf_src_nb_vert) {
		int is_concave_point = 1;
		FOR(j, convex_nb_vert) {
			FindConcavePoint(rpf_src.rpf_vert[k], rpf_dst.rpf_vert[j],
				is_concave_point);
		}
		if (is_concave_point) {
			CopyRpf(rpf_temp, rpf_src, k, pre_nbvert);
		}
	}

	FOR(j, convex_nb_vert) {
		int is_concave_point = 1;
		FOR(k, rpf_src_nb_vert) {
			FindConcavePoint(rpf_src.rpf_vert[k], rpf_dst.rpf_vert[j],
				is_concave_point);
		}
		if (is_concave_point) {
			CopyRpf(rpf_temp, rpf_dst, j, pre_nbvert);
		}
	}
	rpf_temp.nb_vert = pre_nbvert;
	FOR(j, rpf_temp.nb_vert) {
		rpf_dst.rpf_vert[j] = rpf_temp.rpf_vert[j];
	}
	rpf_dst.nb_vert = pre_nbvert;
	
}

// 计算两个点的极角
__device__ float calculatePolarAngle(float3 center, float3 point, float3 normal, float3 base) {
	float3 a = make_float3(point.x - center.x, point.y - center.y, point.z - center.z);
	float3 pt_cross_center = cross3(a, base);
	float dotNormal = dot3(pt_cross_center, normal);
	float dot_pt_center = dot3(a, base);
	float at = atan2(dotNormal, dot_pt_center);
	//float at = atan2(point.y * 100 - center.y * 100, point.x * 100 - center.x * 100);
	if (at < 0) {
		return at = at + 2 * PI;
	}
	return at;
}



__device__ void ReverseSortFace(int seed, int nclips, AllRestrictedPowerFaces* all_rpfs, float* facets_normal, size_t facets_normal_pitch,	int* facets_id) {
	for (int i = 0; i <= nclips; i++) { // 逆序 排序
		float3 centorSingleRpf = make_float3(0, 0, 0);
		float3 normal = make_float3(0, 0, 0);
		RestrictedPowerFace rpf = all_rpfs[seed].rpf[i];
		int nbvert = rpf.nb_vert;
		if (nbvert < 3) {
			continue;
		}
		for (int j = 0; j < nbvert; j++) {
			centorSingleRpf.x += rpf.rpf_vert[j].x;
			centorSingleRpf.y += rpf.rpf_vert[j].y;
			centorSingleRpf.z += rpf.rpf_vert[j].z;
		}
		centorSingleRpf.x /= nbvert;
		centorSingleRpf.y /= nbvert;
		centorSingleRpf.z /= nbvert;

		normal.x = facets_normal[facets_id[i]];// 这个平面的法向量
		normal.y = facets_normal[facets_id[i] + facets_normal_pitch];
		normal.z = facets_normal[facets_id[i] + 2 * facets_normal_pitch];

		float3 base = make_float3(rpf.rpf_vert[1].x - centorSingleRpf.x,
			rpf.rpf_vert[1].y - centorSingleRpf.y,
			rpf.rpf_vert[1].z - centorSingleRpf.z);

		for (int j = 0; j < nbvert - 1; j++) {
			for (int t = 0; t < nbvert - j - 1; t++) {
				float polarAngleT = calculatePolarAngle(centorSingleRpf, rpf.rpf_vert[t + 1], normal, base);
				float polarAngleJ = calculatePolarAngle(centorSingleRpf, rpf.rpf_vert[t], normal, base);
				if (polarAngleT < polarAngleJ) {
					float3 temp_vert = rpf.rpf_vert[t];
					rpf.rpf_vert[t] = rpf.rpf_vert[t + 1];
					rpf.rpf_vert[t + 1] = temp_vert;

					int2 temp_neigh = rpf.rpf_neig[t];
					rpf.rpf_neig[t] = rpf.rpf_neig[t + 1];
					rpf.rpf_neig[t + 1] = temp_neigh;
				}
			}
		}
		all_rpfs[seed].rpf[i] = rpf;
	}
}

	__device__ void comput_surface_area(RestrictedPowerFace rpf, float& S) {
		float S1, S2, S3, pt, t;
		FOR(i, rpf.nb_vert - 2) {
			S1 = sqrtf((rpf.rpf_vert[0].x - rpf.rpf_vert[i + 1].x) * (rpf.rpf_vert[0].x - rpf.rpf_vert[i + 1].x)
				+ (rpf.rpf_vert[0].y - rpf.rpf_vert[i + 1].y) * (rpf.rpf_vert[0].y - rpf.rpf_vert[i + 1].y)
				+ (rpf.rpf_vert[0].z - rpf.rpf_vert[i + 1].z) * (rpf.rpf_vert[0].z - rpf.rpf_vert[i + 1].z));
			S2 = sqrtf((rpf.rpf_vert[i + 1].x - rpf.rpf_vert[i + 2].x) * (rpf.rpf_vert[i + 1].x - rpf.rpf_vert[i + 2].x)
				+ (rpf.rpf_vert[i + 1].y - rpf.rpf_vert[i + 2].y) * (rpf.rpf_vert[i + 1].y - rpf.rpf_vert[i + 2].y)
				+ (rpf.rpf_vert[i + 1].z - rpf.rpf_vert[i + 2].z) * (rpf.rpf_vert[i + 1].z - rpf.rpf_vert[i + 2].z));
			S3 = sqrtf((rpf.rpf_vert[0].x - rpf.rpf_vert[i + 2].x) * (rpf.rpf_vert[0].x - rpf.rpf_vert[i + 2].x)
				+ (rpf.rpf_vert[0].y - rpf.rpf_vert[i + 2].y) * (rpf.rpf_vert[0].y - rpf.rpf_vert[i + 2].y)
				+ (rpf.rpf_vert[0].z - rpf.rpf_vert[i + 2].z) * (rpf.rpf_vert[0].z - rpf.rpf_vert[i + 2].z));
			pt = (S1 + S2 + S3) / 2;
			t = pt * (pt - S1) * (pt - S2) * (pt - S3);
			if (t > 0) S += sqrtf(t);
		}
	}

	__device__ void compute_barycenter_of_rpf_GPU(int seed,
		float* pts, size_t pts_pitch, AllRestrictedPowerFaces* rpfs, float* rpf_cell_bary, size_t rpf_cell_bary_pitch) {

		float sum_bary_x = 0, sum_bary_y = 0, sum_bary_z = 0;
		float sum_s = 0;
		for (int index = 0; index < rpfs[seed].length; index++) {
			float bary_x = 0, bary_y = 0, bary_z = 0;

			FOR(i, rpfs[seed].rpf[index].nb_vert) {
				bary_x += rpfs[seed].rpf[index].rpf_vert[i].x;
				bary_y += rpfs[seed].rpf[index].rpf_vert[i].y;
				bary_z += rpfs[seed].rpf[index].rpf_vert[i].z;
			}
			bary_x /= rpfs[seed].rpf[index].nb_vert;
			bary_y /= rpfs[seed].rpf[index].nb_vert;
			bary_z /= rpfs[seed].rpf[index].nb_vert;

			float cur_s = 0;
			comput_surface_area(rpfs[seed].rpf[index], cur_s);

			bary_x *= cur_s;
			bary_y *= cur_s;
			bary_z *= cur_s;

			sum_s += cur_s;
			sum_bary_x += bary_x;
			sum_bary_y += bary_y;
			sum_bary_z += bary_z;
		}
		rpf_cell_bary[seed] = sum_bary_x / sum_s;
		rpf_cell_bary[seed + rpf_cell_bary_pitch] = sum_bary_y / sum_s;
		rpf_cell_bary[seed + 2 * rpf_cell_bary_pitch] = sum_bary_z / sum_s;
	}

	__device__ void FindCommonEdge(float3* common, RestrictedPowerFace a, RestrictedPowerFace b) {
		int commont = 0;
		FOR(s, a.nb_vert) {
			FOR(t, b.nb_vert) {
				if (a.rpf_vert[s].x == b.rpf_vert[t].x &&
					a.rpf_vert[s].y == b.rpf_vert[t].y &&
					a.rpf_vert[s].z == b.rpf_vert[t].z) {
					common[commont] = a.rpf_vert[s];
					commont++;
				}
			}
		}
	}

	// cad 模型特征保留
	__device__ void compute_barycenter_of_rpf_GPU_CAD(int seed,
		float* pts, size_t pts_pitch, AllRestrictedPowerFaces* rpfs, float* rpf_cell_bary, size_t rpf_cell_bary_pitch) {

		float sum_bary_x = 0, sum_bary_y = 0, sum_bary_z = 0;
		float sum_s = 0;
		for (int index = 0; index < rpfs[seed].length; index++) {
			float bary_x = 0, bary_y = 0, bary_z = 0;

			FOR(i, rpfs[seed].rpf[index].nb_vert) {
				bary_x += rpfs[seed].rpf[index].rpf_vert[i].x;
				bary_y += rpfs[seed].rpf[index].rpf_vert[i].y;
				bary_z += rpfs[seed].rpf[index].rpf_vert[i].z;
			}
			bary_x /= rpfs[seed].rpf[index].nb_vert;
			bary_y /= rpfs[seed].rpf[index].nb_vert;
			bary_z /= rpfs[seed].rpf[index].nb_vert;

			float cur_s = 0;
			comput_surface_area(rpfs[seed].rpf[index], cur_s);

			bary_x *= cur_s;
			bary_y *= cur_s;
			bary_z *= cur_s;

			sum_s += cur_s;
			sum_bary_x += bary_x;
			sum_bary_y += bary_y;
			sum_bary_z += bary_z;
		}
		rpf_cell_bary[seed] = sum_bary_x / sum_s;
		rpf_cell_bary[seed + rpf_cell_bary_pitch] = sum_bary_y / sum_s;
		rpf_cell_bary[seed + 2 * rpf_cell_bary_pitch] = sum_bary_z / sum_s;
	}

	__device__ void NotInCurveFace(int& commont, float3* common_point, AllRestrictedPowerFaces all_rpf_curve) {
		FOR(p, 3) {
			FOR(q, all_rpf_curve.rpf[p].nb_vert) {
				if (common_point[0].x == all_rpf_curve.rpf[p].rpf_vert[q].x &&
					common_point[0].y == all_rpf_curve.rpf[p].rpf_vert[q].y &&
					common_point[0].z == all_rpf_curve.rpf[p].rpf_vert[q].z)
					commont = 1;
			}
		}
	}

	__device__ void InCurveFace(int& commont, float3* common_point, AllRestrictedPowerFaces all_rpf_curve) {
		FOR(p, 3) {
			FOR(q, all_rpf_curve.rpf[p].nb_vert) {
				if (common_point[0].x == all_rpf_curve.rpf[p].rpf_vert[q].x &&
					common_point[0].y == all_rpf_curve.rpf[p].rpf_vert[q].y &&
					common_point[0].z == all_rpf_curve.rpf[p].rpf_vert[q].z)
					commont = 0;
			}
		}
	}

	__device__ void FindCommonPoint(RestrictedPowerFace& rpf_common, int& nb_vert , RestrictedPowerFace rpf_concave, RestrictedPowerFace rpf_curve) {
		FOR(s, rpf_concave.nb_vert) {
			// a 和 b 的凹面上的点中，也在a和c的凸面中的点
			FOR(t, rpf_curve.nb_vert) {
				if (rpf_concave.rpf_vert[s].x == rpf_curve.rpf_vert[t].x &&
					rpf_concave.rpf_vert[s].y == rpf_curve.rpf_vert[t].y &&
					rpf_concave.rpf_vert[s].z == rpf_curve.rpf_vert[t].z) {
					rpf_common.rpf_vert[nb_vert] = rpf_curve.rpf_vert[t];
					nb_vert++;
				}
			}
		}
	}

	__device__ void SaveCurvePoint(int seed, RestrictedPowerFace& rpf_curve, int& nb_vert, RestrictedPowerFace rpf_src1, RestrictedPowerFace rpf_src2) {
		FOR(i, rpf_src1.nb_vert) {
			rpf_curve.rpf_vert[nb_vert] = rpf_src1.rpf_vert[i];
			nb_vert++;
		}
		FOR(i, rpf_src2.nb_vert) {
			rpf_curve.rpf_vert[nb_vert] = rpf_src2.rpf_vert[i];
			nb_vert++;
		}
	}

	__device__ void InsertAllPoint(int seed, RestrictedPowerFace& rpf, float3 start, float3 end, float3 insert_point) {
		int start_pos = 0;
		int end_pos = 0;
		FOR(i, rpf.nb_vert) {
			if (start.x == rpf.rpf_vert[i].x && start.y == rpf.rpf_vert[i].y && start.z == rpf.rpf_vert[i].z) {
				start_pos = i;// 插入那个可能是凹的点
			}
			if (end.x == rpf.rpf_vert[i].x && end.y == rpf.rpf_vert[i].y && end.z == rpf.rpf_vert[i].z) {
				end_pos = i;// 插入那个可能是凹的点
			}
		}
		if(start_pos == 0 && end_pos == rpf.nb_vert - 1){
			rpf.rpf_vert[rpf.nb_vert] = insert_point;
			rpf.nb_vert = rpf.nb_vert + 1;

		}
		else if(end_pos == 0 && start_pos == rpf.nb_vert - 1){
			rpf.rpf_vert[rpf.nb_vert] = insert_point;
			rpf.nb_vert = rpf.nb_vert + 1;
		}
		else {
			int insert_pos = max(start_pos, end_pos);
			for (int i = rpf.nb_vert - 1; i >= insert_pos; i--) {
				int t = i + 1;
				rpf.rpf_vert[t] = rpf.rpf_vert[i];
			}

			rpf.rpf_vert[insert_pos] = insert_point;
			rpf.nb_vert = rpf.nb_vert + 1;
		}

	}

	__device__ void  NotInCommonEdge(float3 pt, float3 *common_point, int& flag) {
		FOR(i, 2) {
			if (pt.x == common_point[i].x && pt.y == common_point[i].y && pt.z == common_point[i].z) {
				flag = 1;
				return;
			}
		}
	}

	__device__ void NotInCurve(float3 pt, RestrictedPowerFace rpf, int& flag) {
		FOR(i, rpf.nb_vert) {
			if (pt.x == rpf.rpf_vert[i].x && pt.y == rpf.rpf_vert[i].y && pt.z == rpf.rpf_vert[i].z) {
				flag = 1;
				return;
			}
		}
	}

	__device__ void FindPointInCurve(int seed, float3& start, float3* common_point, RestrictedPowerFace rpf) {
		int cnt = 0;
		/*FOR(j, 2) {
			if (seed == 1567) {
				printf("common_point v %f %f %f \n", common_point[j].x, common_point[j].y, common_point[j].z);
			}
		}*/
		FOR(i, rpf.nb_vert) {
			/*	if (seed == 1567) {
					printf("rpf v %f %f %f \n",	rpf.rpf_vert[i].x, rpf.rpf_vert[i].y, rpf.rpf_vert[i].z);
				}*/
			FOR(j, 2) {
				if (rpf.rpf_vert[i].x == common_point[j].x && rpf.rpf_vert[i].y == common_point[j].y && rpf.rpf_vert[i].z == common_point[j].z) {
					start = rpf.rpf_vert[i];
				}
			}
		}
	}

	__device__ void OneConcaveTwoCurve(int seed, float* facets_normal, size_t facets_normal_pitch, int* facets_id,
		AllRestrictedPowerFaces* all_rpfs, int a, int b, int c, float3 all_point, AllRestrictedPowerFaces all_rpf_curve,
		RestrictedPowerFace rpf_concave_a_b, RestrictedPowerFace rpf_concave_b_a, // a凹b, a凸c, b凸c;
		RestrictedPowerFace rpf_curve_a_c, RestrictedPowerFace rpf_curve_c_a, RestrictedPowerFace rpf_curve_b_c, RestrictedPowerFace rpf_curve_c_b) {
		int all_nb_vert[3] = { 0, 0, 0 };
		// c 保留所有的点
		FOR(i, rpf_curve_c_a.nb_vert) {
			all_rpfs[seed].rpf[c].rpf_vert[all_nb_vert[2]] = rpf_curve_c_a.rpf_vert[i];
			all_nb_vert[2]++;
		}
		all_rpfs[seed].rpf[c].nb_vert = all_nb_vert[2];

		FOR(i, rpf_curve_c_b.nb_vert) {
			int flag = 0;
			FOR(j, all_rpfs[seed].rpf[c].nb_vert) {
				if (rpf_curve_c_b.rpf_vert[i].x == all_rpfs[seed].rpf[c].rpf_vert[j].x &&
					rpf_curve_c_b.rpf_vert[i].y == all_rpfs[seed].rpf[c].rpf_vert[j].y &&
					rpf_curve_c_b.rpf_vert[i].z == all_rpfs[seed].rpf[c].rpf_vert[j].z) {
					flag = 1;
				}
			}
			if (flag == 0) {
				all_rpfs[seed].rpf[c].rpf_vert[all_nb_vert[2]] = rpf_curve_c_b.rpf_vert[i];
				all_nb_vert[2]++;
			}
		}
		all_rpfs[seed].rpf[c].nb_vert = all_nb_vert[2];

		// 求a上的点
		float3 common_point[2]; // a中的点  a和c公共边的点中，不在3凸面上的点  求 1 3 公共边上的点
		FindCommonEdge(common_point, rpf_curve_a_c, rpf_curve_c_a);
		int commont = 0;  // 求a c公共边上的点，不在凸面上的那个
		NotInCurveFace(commont, common_point, all_rpf_curve);
		all_rpfs[seed].rpf[a].rpf_vert[all_nb_vert[0]] = common_point[commont];   // 这个点 存入 a rpf里
		all_nb_vert[0]++;
		
		float3 start = common_point[commont];
		
		all_rpfs[seed].rpf[a].rpf_vert[all_nb_vert[0]] = all_point;   // 这个点 存入 1 rpf里
		all_nb_vert[0]++;
		// a和b公共边的点中，在3凸面上的点
		FindCommonEdge(common_point, rpf_concave_a_b, rpf_concave_b_a); // 求 1 2 公共边上的点
		commont = 1;  // 求a b公共边上的点，在凸面上的那个
		InCurveFace(commont, common_point, all_rpf_curve);

		all_rpfs[seed].rpf[a].rpf_vert[all_nb_vert[0]] = common_point[commont];  // 这个点 存入 1 和 2 的rpf里
		all_nb_vert[0]++;
		all_rpfs[seed].rpf[b].rpf_vert[all_nb_vert[1]] = common_point[commont];
		all_nb_vert[1]++;

		// a 和 b 的凹面上的点中，也在 a 和 c 的凸面中的点
		FindCommonPoint(all_rpfs[seed].rpf[a], all_nb_vert[0], rpf_concave_a_b, rpf_curve_a_c);


		//求b上的点
		FindCommonEdge(common_point, rpf_curve_b_c, rpf_curve_c_b); // 求 2 3 公共边上的点 b和c公共边的点中，不在3凸面上的点
		
		commont = 0;  // 求公共边上的点，不在凸面上的那个
		NotInCurveFace(commont, common_point, all_rpf_curve);
		all_rpfs[seed].rpf[b].rpf_vert[all_nb_vert[1]] = common_point[commont];   // 这个点 存入 2 rpf里
		all_nb_vert[1]++;

		float3 end = common_point[commont];
		all_rpfs[seed].rpf[b].rpf_vert[all_nb_vert[1]] = all_point;   // 这个点 存入 2 rpf里
		all_nb_vert[1]++;

		//a 和 b 的凹面上的点中，也在 b 和 c 的凸面中的点
		FindCommonPoint(all_rpfs[seed].rpf[b], all_nb_vert[1], rpf_concave_b_a, rpf_curve_b_c);

		all_rpfs[seed].rpf[a].nb_vert = all_nb_vert[0];
		all_rpfs[seed].rpf[b].nb_vert = all_nb_vert[1];
		all_rpfs[seed].rpf[c].nb_vert = all_nb_vert[2];
		ReverseSortFace(seed, 2, all_rpfs, facets_normal, facets_normal_pitch, facets_id);

		InsertAllPoint(seed, all_rpfs[seed].rpf[c], start, end, all_point);
	

	}



	__device__ void TwoConcaveOneCurve(int seed, float* facets_normal, size_t facets_normal_pitch, int* facets_id,
		AllRestrictedPowerFaces* all_rpfs, int a, int b, int c, float3 all_point, AllRestrictedPowerFaces all_rpf_curve,
		RestrictedPowerFace rpf_curve_a_c, RestrictedPowerFace rpf_curve_c_a,
		RestrictedPowerFace rpf_concave_a_b, RestrictedPowerFace rpf_concave_b_a, RestrictedPowerFace rpf_concave_b_c, RestrictedPowerFace rpf_concave_c_b) {
		int all_nb_vert[3] = { 0, 0 ,0 };
		all_rpfs[seed].rpf[a].rpf_vert[all_nb_vert[0]] = all_point;  //求a上的点    // 这个点 存入 1 rpf里
		all_nb_vert[0]++;

		float3 common_point[2]; // 求两个凸的公共边上的点  // a上剔除掉1一个点 其余在凹面上的点都要  还要再加上一个点
		FindCommonEdge(common_point, rpf_curve_a_c, rpf_curve_c_a);

		int commont = 0;  // 求a c公共边上的点，不在3凸面上的那个
		NotInCurveFace(commont, common_point, all_rpf_curve);
		all_rpfs[seed].rpf[a].rpf_vert[all_nb_vert[0]] = common_point[commont];  // 这个点 存入 1 和 3 的rpf里
		all_nb_vert[0]++;
		all_rpfs[seed].rpf[c].rpf_vert[all_nb_vert[2]] = common_point[commont];
		all_nb_vert[2]++;

		int except_point[64] = { -1 };
		int concave_nb_vert = rpf_concave_a_b.nb_vert;  //求a凸面上剔除掉的点   找到在a凹b的 a凹面上 但不在 a凸c的 a凸面上的点  a凹b,a凸c,b凹c;
		FindCommonEdge(common_point, rpf_concave_a_b, rpf_concave_b_a); //  ab 公共边上 但是不在3凸面上的那个点 也不要  对于a来说 不要
		commont = 1;  // 求a b公共边上的点，在凸面上的那个
		InCurveFace(commont, common_point, all_rpf_curve);
		float3 start = common_point[commont];
		commont = 0;
		NotInCurveFace(commont, common_point, all_rpf_curve);

		int except_nb = 0;
		FOR(i, concave_nb_vert) {
			int isInCurve = 0;
			int isInCommonEdge = 0;
			NotInCurve(rpf_concave_a_b.rpf_vert[i], rpf_curve_a_c, isInCurve); // 判断这个点是否在a凸c的 a凸面上 或者在a凹b的 公共边里，都不在，则保存
			NotInCommonEdge(rpf_concave_a_b.rpf_vert[i], common_point, isInCommonEdge);
			if (isInCurve == 0 && isInCommonEdge == 0) {
				except_point[except_nb] = i;
				except_nb++;
			}
			if (common_point[commont].x == rpf_concave_a_b.rpf_vert[i].x &&
				common_point[commont].y == rpf_concave_a_b.rpf_vert[i].y &&
				common_point[commont].z == rpf_concave_a_b.rpf_vert[i].z) {
				except_point[except_nb] = i;
				except_nb++;
			}
		}
		FOR(i, concave_nb_vert) {
			int isExcept = 0;
			FOR(j, except_nb) {
				if (i == except_point[j]) {
					isExcept = 1;
				}
			}
			if (isExcept == 0) {
				all_rpfs[seed].rpf[a].rpf_vert[all_nb_vert[0]] = rpf_concave_a_b.rpf_vert[i];
				all_nb_vert[0]++;
			}
		}

		FOR(i, rpf_concave_b_a.nb_vert) {   // b 两个凹面上的所有点都要
			all_rpfs[seed].rpf[b].rpf_vert[all_nb_vert[1]] = rpf_concave_b_a.rpf_vert[i];
			all_nb_vert[1]++;
		}
		all_rpfs[seed].rpf[b].nb_vert = all_nb_vert[1];

		FOR(i, rpf_concave_b_c.nb_vert) {
			int flag = 0;
			FOR(j, all_rpfs[seed].rpf[b].nb_vert) {
				if (rpf_concave_b_c.rpf_vert[i].x == all_rpfs[seed].rpf[b].rpf_vert[j].x &&
					rpf_concave_b_c.rpf_vert[i].y == all_rpfs[seed].rpf[b].rpf_vert[j].y &&
					rpf_concave_b_c.rpf_vert[i].z == all_rpfs[seed].rpf[b].rpf_vert[j].z) {
					flag = 1;
				}
			}
			if (flag == 0) {
				all_rpfs[seed].rpf[b].rpf_vert[all_nb_vert[1]] = rpf_concave_b_c.rpf_vert[i];
				all_nb_vert[1]++;
			}
		}
		
		all_rpfs[seed].rpf[c].rpf_vert[all_nb_vert[2]] = all_point;   	// 求c上的点  // 这个点 存入 1 rpf里
		all_nb_vert[2]++;
		concave_nb_vert = rpf_concave_c_b.nb_vert;  //  找到在c凹b的 c凹面上 但是既不在 a凸c的 c凸面上 也不在c凹b的 公共边里的, 剔除它  a凹b,a凸c,b凹c;
		FindCommonEdge(common_point, rpf_concave_b_c, rpf_concave_c_b);//  cb 公共边上 但是不在3凸面上的那个点 也不要  对于c来说 不要
		commont = 1;  // 求c b公共边上的点，在凸面上的那个
		InCurveFace(commont, common_point, all_rpf_curve);
		float3 end = common_point[commont];

		commont = 0;
		NotInCurveFace(commont, common_point, all_rpf_curve);

		except_nb = 0;
		FOR(i, concave_nb_vert) {
			int isInCommonEdge = 0;
			int isInCurve = 0;

			NotInCurve(rpf_concave_c_b.rpf_vert[i], rpf_curve_c_a, isInCurve); //判断这个点是否在b凸c的 c凸面上 或者在c凹a的 公共边里，都不在，则
			NotInCommonEdge(rpf_concave_c_b.rpf_vert[i], common_point, isInCommonEdge);
			if (isInCurve == 0 && isInCommonEdge == 0) {
				except_point[except_nb] = i;
				except_nb++;
			}
			if (common_point[commont].x == rpf_concave_c_b.rpf_vert[i].x &&
				common_point[commont].y == rpf_concave_c_b.rpf_vert[i].y &&
				common_point[commont].z == rpf_concave_c_b.rpf_vert[i].z) {

				except_point[except_nb] = i;
				except_nb++;
			}
		}

		FOR(i, concave_nb_vert) {
			int isExcept = 0;
			FOR(j, except_nb) {
				if (i == except_point[j]) {
					isExcept = 1;
				}
			}
			if (isExcept == 0) {
				all_rpfs[seed].rpf[c].rpf_vert[all_nb_vert[2]] = rpf_concave_c_b.rpf_vert[i];
				all_nb_vert[2]++;
			}
		}
		all_rpfs[seed].rpf[a].nb_vert = all_nb_vert[0];
		all_rpfs[seed].rpf[b].nb_vert = all_nb_vert[1];
		all_rpfs[seed].rpf[c].nb_vert = all_nb_vert[2];
		
		ReverseSortFace(seed, 2, all_rpfs, facets_normal, facets_normal_pitch, facets_id);
		InsertAllPoint(seed, all_rpfs[seed].rpf[b], start, end, all_point);
	}
	
	__global__ void compute_restricted_power_face_on_GPU(int nbpts, float* vert, size_t vert_pitch, float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch, 
		float* pts_weights, float* pts_density, bool flag, float* pts_normal, size_t pts_normal_pitch, float* facets_normal, size_t facets_normal_pitch, 
		int* vertices_to_facets, int* idx, size_t idx_pitch, int* facet, int* fsize, VoronoiCell* voronoi_cells, AllRestrictedPowerFaces* all_rpfs, 
		AllRestrictedPowerFaces* all_rpf_copy, float* rpf_cell_bary, size_t rpf_cell_bary_pitch, int* is_concave, float* facet_centroid, size_t facet_centroid_pitch, int nbfacets) {

		int seed = blockIdx.x * blockDim.x + threadIdx.x;
		if (seed >= nbpts)  return;

		all_rpfs[seed].length = 0;
		ConvexCell cc(voronoi_cells[seed], &voronoi_cells[seed].status);
		float cover_dis = voronoi_cells[seed].dis;

		int facets_id[3] = { -1, -1, -1 };
		// 找到当前点所对应的原始三角面片,也就是第一刀的切面的方向
		facets_id[0] = vertices_to_facets[seed];  
		
		// 第一次切
		int nclips = 0;
		float3 cur_facet_pt = make_float3(facet_centroid[facets_id[0]], facet_centroid[facets_id[0] + facet_centroid_pitch], facet_centroid[facets_id[0] + 2 * facet_centroid_pitch]);
		
		post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[0], cc, cur_facet_pt, all_rpfs[seed].rpf[nclips]);
		all_rpfs[seed].length++;

		// 要切第二次，则保留第一次切的平面，为了求凹面做准备
	
		CopyRpfs(all_rpf_copy[seed].rpf[0], all_rpfs[seed].rpf[nclips]);

		//判断要不要第二次切
		float3 facet_pt = make_float3(0, 0, 0);
		is_need_to_clip(seed, pts, pts_pitch, facets_id[0], idx, idx_pitch, facet, fsize, facets_normal, facets_normal_pitch, vert, vert_pitch,
			facets_id[1], facet_pt, facet_centroid, facet_centroid_pitch, nbfacets, cover_dis);
		
		if (facets_id[1] == -1) { // 如果不切第二次，直接返回
			compute_barycenter_of_rpf_GPU(seed, pts, pts_pitch,  all_rpfs, rpf_cell_bary, rpf_cell_bary_pitch);
			return;
		}
		
		//第二次切
		nclips++;
		post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[1], cc, facet_pt, all_rpfs[seed].rpf[nclips]);// 这里是第二次切的凸面
		int has_commont = 0;
		if (all_rpfs[seed].rpf[0].nb_vert == all_rpfs[seed].rpf[1].nb_vert) {
			
			FOR(s, all_rpfs[seed].rpf[0].nb_vert) {
				// 如果第一刀和第二刀的所有面都一样 就说明没有切到
					if (all_rpfs[seed].rpf[1].rpf_vert[s].x == all_rpfs[seed].rpf[0].rpf_vert[s].x &&
						all_rpfs[seed].rpf[1].rpf_vert[s].y == all_rpfs[seed].rpf[0].rpf_vert[s].y &&
						all_rpfs[seed].rpf[1].rpf_vert[s].z == all_rpfs[seed].rpf[0].rpf_vert[s].z) {
						has_commont++;
					}
			}
			if (has_commont == all_rpfs[seed].rpf[0].nb_vert) {
				compute_barycenter_of_rpf_GPU(seed, pts, pts_pitch,  all_rpfs, rpf_cell_bary, rpf_cell_bary_pitch);
				return; // 没有切到 不做后面处理 直接返回
			}
		}

		all_rpfs[seed].length++;
		FindSurface(seed, all_rpfs, all_rpfs[seed].length, cc);  // 保存顺着流程切下来的所有的面，也就是都是凸面

		// 如果第二刀和第一刀 之间没有公共点  就不要第二刀的 只要第一刀的
		has_commont = 0;
		FOR(s, all_rpfs[seed].rpf[0].nb_vert) {
			FOR(t, all_rpfs[seed].rpf[1].nb_vert) {
				if (all_rpfs[seed].rpf[0].rpf_vert[s].x == all_rpfs[seed].rpf[1].rpf_vert[t].x &&
					all_rpfs[seed].rpf[0].rpf_vert[s].y == all_rpfs[seed].rpf[1].rpf_vert[t].y &&
					all_rpfs[seed].rpf[0].rpf_vert[s].z == all_rpfs[seed].rpf[1].rpf_vert[t].z) {
					has_commont++;
				}
			}
		}
		if (has_commont == 0) {
			all_rpfs[seed].length--;
			CopyRpfs(all_rpfs[seed].rpf[0], all_rpf_copy[seed].rpf[0]);
			compute_barycenter_of_rpf_GPU(seed, pts, pts_pitch,  all_rpfs, rpf_cell_bary, rpf_cell_bary_pitch);
		
			return; // 没有切到 不做后面处理 直接返回
		}

		//判断要不要第三次切
		float3 th_facet_pt = make_float3(0, 0, 0);
		is_need_to_clip_th(seed, pts, pts_pitch, facets_id[0], idx, idx_pitch, facet, fsize, facets_normal, facets_normal_pitch, vert, vert_pitch, facets_id[1], facet_pt, facets_id[2],
			th_facet_pt, facet_centroid, facet_centroid_pitch, cover_dis);
		
		AllRestrictedPowerFaces all_rpf_concave_1_2;
		AllRestrictedPowerFaces all_rpf_curve_1_2;

		// 第三次切
		float3 all_point = make_float3(0, 0, 0);
		
		if (facets_id[2] != -1) {
			// 先保存一下 之前已经切好的两面
			for (int i = 0; i < 2; i++) {
				CopyRpfs(all_rpf_curve_1_2.rpf[i], all_rpfs[seed].rpf[i]);
				CopyRpfs(all_rpf_concave_1_2.rpf[i], all_rpfs[seed].rpf[i]);
			}

		nclips++;
		post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[2], cc, th_facet_pt, all_rpfs[seed].rpf[nclips]);// 这里是第三次切的凸面
		has_commont = 0;
		if (all_rpfs[seed].rpf[1].nb_vert == all_rpfs[seed].rpf[2].nb_vert) {
			FOR(s, all_rpfs[seed].rpf[1].nb_vert) {
				// 如果第三刀和第二刀的所有面都一样 就说明没有切到
				if (all_rpfs[seed].rpf[1].rpf_vert[s].x == all_rpfs[seed].rpf[2].rpf_vert[s].x &&
					all_rpfs[seed].rpf[1].rpf_vert[s].y == all_rpfs[seed].rpf[2].rpf_vert[s].y &&
					all_rpfs[seed].rpf[1].rpf_vert[s].z == all_rpfs[seed].rpf[2].rpf_vert[s].z) {
					has_commont++;
				}
			}
		}
		if (has_commont == all_rpfs[seed].rpf[1].nb_vert) {
				facets_id[2] = -1;
			}
		}

		if (facets_id[2] != -1) {
			all_rpfs[seed].length++;  // 切到了
			FindSurface(seed, all_rpfs, all_rpfs[seed].length, cc);  // 顺着流程切下来的所有的面，也就是都是凸面

			int all_commont = 0;
			//如果第三刀  和 第一刀 和第二刀 的 之间没有公共点 就不要第三刀的 只要前两刀的
			FOR(s, all_rpfs[seed].rpf[0].nb_vert) {
				FOR(q, all_rpfs[seed].rpf[1].nb_vert) {
					if (all_rpfs[seed].rpf[0].rpf_vert[s].x == all_rpfs[seed].rpf[1].rpf_vert[q].x &&
						all_rpfs[seed].rpf[0].rpf_vert[s].y == all_rpfs[seed].rpf[1].rpf_vert[q].y &&
						all_rpfs[seed].rpf[0].rpf_vert[s].z == all_rpfs[seed].rpf[1].rpf_vert[q].z) {
						FOR(t, all_rpfs[seed].rpf[2].nb_vert) {
							if (all_rpfs[seed].rpf[1].rpf_vert[q].x == all_rpfs[seed].rpf[2].rpf_vert[t].x &&
								all_rpfs[seed].rpf[1].rpf_vert[q].y == all_rpfs[seed].rpf[2].rpf_vert[t].y &&
								all_rpfs[seed].rpf[1].rpf_vert[q].z == all_rpfs[seed].rpf[2].rpf_vert[t].z) {
								all_point = all_rpfs[seed].rpf[2].rpf_vert[t];
								all_commont++;
							}
						}
					}
				}
			}
			if (all_commont == 0) {
				facets_id[2] = -1;
				all_rpfs[seed].length--;
				for (int i = 0; i < 2; i++) {
					CopyRpfs(all_rpfs[seed].rpf[i], all_rpf_curve_1_2.rpf[i]);
				}
			}
		}
		
		if (facets_id[2] == -1) { // 如果不切第三次 则处理两次切的情况
			is_concave[seed] = 0;
			is_in_concave(seed, cur_facet_pt, facet_pt, facets_id[0], facets_id[1], facets_normal, facets_normal_pitch, is_concave[seed]); // 判断切两刀的 两个面是不是凹的
			// 如果是凹面
			if (is_concave[seed]) {  // 求凹面的 face 剔除的方法
				compute_voro_cell(pts, pts_pitch, pts_weights, pts_knn, pts_knn_pitch, facets_normal, facets_normal_pitch, vertices_to_facets, pts_normal, pts_normal_pitch, pts_density, seed, voronoi_cells[seed], flag);
				ConvexCell cc_copy_2(voronoi_cells[seed], &voronoi_cells[seed].status);
				post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[1], cc_copy_2, facet_pt, all_rpf_copy[seed].rpf[1]); //求只切第2刀的全部的面
				FindConcaveSurface(seed, all_rpf_copy[seed].rpf[0], all_rpfs[seed].rpf[0]);   // 求第一个面的凹面
				// 求第二个面的凹面
				FindConcaveSurface(seed, all_rpf_copy[seed].rpf[1], all_rpfs[seed].rpf[1]);
			}
			ReverseSortFace(seed, nclips, all_rpfs, facets_normal, facets_normal_pitch, facets_id);
			
			// CAD 模型的切两次，需要保留特征边，让质心直接在两个面的公共边的中点上

			compute_barycenter_of_rpf_GPU(seed, pts, pts_pitch,  all_rpfs, rpf_cell_bary, rpf_cell_bary_pitch);
			return;
		}

		ReverseSortFace(seed, nclips, all_rpfs, facets_normal, facets_normal_pitch, facets_id); // 判断 三面之间的 凹凸情况 分为四种：1、两两之间都是凸；2、a和b 凹、a和c凸、b和c凸；3、a和b凸、a和c凹、b和c凹；4、两两之间都是凹 

		is_concave[seed] = 0;
		is_in_concave_th(seed, cur_facet_pt, facet_pt, th_facet_pt, facets_id[0], facets_id[1], facets_id[2], facets_normal, facets_normal_pitch, is_concave[seed]); // 判断切三刀的 其中两个面是不是凹的  用面积判断  面积更小是凹的
		/*切三次，三个原始面片f1，f2，f3。0凹面，正常切。否则，分别求它们相互的切两次的rtf，互相为凸的就直接切就可以了，互相为凹的就用之前的办法求。
		可以得到f1与f2的rtf1，f1和f3的rtf2，以及f2和f3的rtf3。然后求一个正常流程的f1，f2，f3的rtf4（就是假设它们是全凸的）*/
		AllRestrictedPowerFaces all_rpf_concave_1_3;
		AllRestrictedPowerFaces all_rpf_curve_1_3;
		AllRestrictedPowerFaces all_rpf_concave_2_3;
		AllRestrictedPowerFaces all_rpf_curve_2_3;
		AllRestrictedPowerFaces all_rpf_curve;
	
		float3 start;
		float3 end;
		
		if (is_concave[seed] != 0) {

			FOR(p, 3) {  //保存一下3凸面的所有点
				FOR(q, all_rpfs[seed].rpf[p].nb_vert) {
					all_rpf_curve.rpf[p].rpf_vert[q] = all_rpfs[seed].rpf[p].rpf_vert[q];
				}
				all_rpf_curve.rpf[p].nb_vert = all_rpfs[seed].rpf[p].nb_vert;
			}
			compute_voro_cell(pts, pts_pitch, pts_weights, pts_knn, pts_knn_pitch, facets_normal, facets_normal_pitch, vertices_to_facets, pts_normal, pts_normal_pitch, pts_density, seed, voronoi_cells[seed], flag);
			ConvexCell cc_copy_2(voronoi_cells[seed], &voronoi_cells[seed].status);
			post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[1], cc_copy_2, facet_pt, all_rpf_copy[seed].rpf[1]); //求只切第2刀的全部的面
			FindConcaveSurface(seed, all_rpf_copy[seed].rpf[0], all_rpf_concave_1_2.rpf[0]);   // 求第一个面的凹面
			FindConcaveSurface(seed, all_rpf_copy[seed].rpf[1], all_rpf_concave_1_2.rpf[1]);  // 求第二个面的凹面

			//第一刀和第三刀之间的情况
			compute_voro_cell(pts, pts_pitch, pts_weights, pts_knn, pts_knn_pitch, facets_normal, facets_normal_pitch, vertices_to_facets, pts_normal, pts_normal_pitch, pts_density, seed, voronoi_cells[seed], flag);
			ConvexCell cc_copy_13(voronoi_cells[seed], &voronoi_cells[seed].status);
			post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[0], cc_copy_13, cur_facet_pt, all_rpfs[seed].rpf[0]); //求只切第1刀和第3刀的全部的凸面
			post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[2], cc_copy_13, th_facet_pt, all_rpfs[seed].rpf[1]);
			FindSurface(seed, all_rpfs, 2, cc_copy_13); // 1和3的凸面

			for (int i = 0; i < 2; i++) { // 保存顺着流程切下来的所有的面，也就是都是凸面  切凸面用all_rpfs  切全部面用all_rpf_copy
				CopyRpfs(all_rpf_curve_1_3.rpf[i], all_rpfs[seed].rpf[i]);
				CopyRpfs(all_rpf_concave_1_3.rpf[i], all_rpfs[seed].rpf[i]);
			}

			compute_voro_cell(pts, pts_pitch, pts_weights, pts_knn, pts_knn_pitch, facets_normal, facets_normal_pitch, vertices_to_facets, pts_normal, pts_normal_pitch, pts_density, seed, voronoi_cells[seed], flag);
			ConvexCell cc_copy_3(voronoi_cells[seed], &voronoi_cells[seed].status);
			post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[2], cc_copy_3, th_facet_pt, all_rpf_copy[seed].rpf[2]); //求只切第3刀的全部的面

			FindConcaveSurface(seed, all_rpf_copy[seed].rpf[0], all_rpf_concave_1_3.rpf[0]); // 1和3，1的凹面
			FindConcaveSurface(seed, all_rpf_copy[seed].rpf[2], all_rpf_concave_1_3.rpf[1]); // 1和3，3的凹面

			//第二刀和第三刀之间的情况
			compute_voro_cell(pts, pts_pitch, pts_weights, pts_knn, pts_knn_pitch, facets_normal, facets_normal_pitch, vertices_to_facets, pts_normal, pts_normal_pitch, pts_density, seed, voronoi_cells[seed], flag);
			ConvexCell cc_copy_23(voronoi_cells[seed], &voronoi_cells[seed].status);
			post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[1], cc_copy_23, facet_pt, all_rpfs[seed].rpf[0]); //求只切第2刀和第3刀的全部的凸面
			post_processing_for_rpf_GPU(seed, facets_normal, facets_normal_pitch, facets_id[2], cc_copy_23, th_facet_pt, all_rpfs[seed].rpf[1]);
			FindSurface(seed, all_rpfs, 2, cc_copy_23);

			for (int i = 0; i < 2; i++) { // 保存顺着流程切下来的所有的面，也就是都是凸面
				CopyRpfs(all_rpf_curve_2_3.rpf[i], all_rpfs[seed].rpf[i]);
				CopyRpfs(all_rpf_concave_2_3.rpf[i], all_rpfs[seed].rpf[i]);
			}
			FindConcaveSurface(seed, all_rpf_copy[seed].rpf[1], all_rpf_concave_2_3.rpf[0]);
			FindConcaveSurface(seed, all_rpf_copy[seed].rpf[2], all_rpf_concave_2_3.rpf[1]);
		}
	 //   /*求rtf1，rtf2，rtf3之间的共有的点（交）。如果是1凹面和2凹面的情况：将互相为凸的rtf中与rtf4中的点相同的剔除（注，该点若为之前求的共有的点则不能剔除，下面的剔除都遵循）；
		//将互相为凹的rtf中与rtf4中不相同的点剔除。每个面剩下的点组合起来就是所求了。如果是3凹面的情况：剔除掉rtf中与rtf4中相同的点。每个面剩下的点组合起来就是所求了*/
		if	(is_concave[seed] == 1) {  // 2: a凹b, a凸c, b凸c;
			//printf("1 seed %d v %f %f %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			OneConcaveTwoCurve(seed, facets_normal, facets_normal_pitch, facets_id, all_rpfs, 0, 1, 2, all_point, all_rpf_curve, all_rpf_concave_1_2.rpf[0], all_rpf_concave_1_2.rpf[1],
				all_rpf_curve_1_3.rpf[0], all_rpf_curve_1_3.rpf[1], all_rpf_curve_2_3.rpf[0], all_rpf_curve_2_3.rpf[1]);

		}	if (is_concave[seed] == 2) { // 3: a凹c, a凸b, c凸b;
			//printf("2 seed %d v %f %f %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			OneConcaveTwoCurve(seed, facets_normal, facets_normal_pitch, facets_id, all_rpfs, 0, 2, 1, all_point, all_rpf_curve, all_rpf_concave_1_3.rpf[0], all_rpf_concave_1_3.rpf[1],
				all_rpf_curve_1_2.rpf[0], all_rpf_curve_1_2.rpf[1], all_rpf_curve_2_3.rpf[1], all_rpf_curve_2_3.rpf[0]);

		}	if (is_concave[seed] == 3) {  //4: c凹b，c凸a,b凸a;
			//printf("3 seed %d  v %f %f %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			OneConcaveTwoCurve(seed, facets_normal, facets_normal_pitch, facets_id, all_rpfs, 2, 1, 0, all_point, all_rpf_curve, all_rpf_concave_2_3.rpf[1], all_rpf_concave_2_3.rpf[0],
				all_rpf_curve_1_3.rpf[1], all_rpf_curve_1_3.rpf[0], all_rpf_curve_1_2.rpf[1], all_rpf_curve_1_2.rpf[0]);

		}	if (is_concave[seed] == 4) {  //5: b凸c，b凹a,a凹c; 
			//printf("4 seed %d v %f %f %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			TwoConcaveOneCurve(seed, facets_normal, facets_normal_pitch, facets_id, all_rpfs, 1, 0, 2, all_point, all_rpf_curve, all_rpf_curve_2_3.rpf[0], all_rpf_curve_2_3.rpf[1],
				all_rpf_concave_1_2.rpf[1], all_rpf_concave_1_2.rpf[0], all_rpf_concave_1_3.rpf[0], all_rpf_concave_1_3.rpf[1]);
			

		}	if (is_concave[seed] == 5) {  //6: a凸b,a凹c,c凹b;
			//printf("5 seed %d v %f %f %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			TwoConcaveOneCurve(seed, facets_normal, facets_normal_pitch, facets_id, all_rpfs, 0, 2, 1, all_point, all_rpf_curve, all_rpf_curve_1_2.rpf[0], all_rpf_curve_1_2.rpf[1],
				all_rpf_concave_1_3.rpf[0], all_rpf_concave_1_3.rpf[1], all_rpf_concave_2_3.rpf[1], all_rpf_concave_2_3.rpf[0]);

		}	if (is_concave[seed] == 6) {  //7: a凸c,a凹b,b凹c;
			//printf("6 seed %d v %f %f %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			TwoConcaveOneCurve(seed, facets_normal, facets_normal_pitch, facets_id, all_rpfs, 0, 1, 2, all_point, all_rpf_curve, all_rpf_curve_1_3.rpf[0], all_rpf_curve_1_3.rpf[1],
				all_rpf_concave_1_2.rpf[0], all_rpf_concave_1_2.rpf[1], all_rpf_concave_2_3.rpf[0], all_rpf_concave_2_3.rpf[1]);
		}
		if (is_concave[seed] == 7) { // 8: a凹b,a凹c,b凹c;  A = a凹b 和 a凹c的交集 b c 同理
			//printf("7 seed %d v %f %f %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			int all_nb_vert[3] = { 0, 0 , 0 };
			FindCommonPoint(all_rpfs[seed].rpf[0], all_nb_vert[0], all_rpf_concave_1_2.rpf[0], all_rpf_concave_1_2.rpf[0]); // 绿色的点 1
			FindCommonPoint(all_rpfs[seed].rpf[1], all_nb_vert[1], all_rpf_concave_1_2.rpf[1], all_rpf_concave_2_3.rpf[0]); // 绿色的点 2
			FindCommonPoint(all_rpfs[seed].rpf[2], all_nb_vert[2], all_rpf_concave_1_3.rpf[1], all_rpf_concave_2_3.rpf[1]); // 绿色的点 3
			float3 common_point[2]; // 求 1 3 公共边上的点
			FindCommonEdge(common_point, all_rpf_concave_1_3.rpf[0], all_rpf_concave_1_3.rpf[1]);
			int commont = 0;  // 求公共边上的点，不在凸面上的那个
			NotInCurveFace(commont, common_point, all_rpf_curve);
			all_rpfs[seed].rpf[0].rpf_vert[all_nb_vert[0]] = common_point[commont];   // 这个点 存入 1 和 3 的rpf里
			all_nb_vert[0]++;
			all_rpfs[seed].rpf[2].rpf_vert[all_nb_vert[2]] = common_point[commont];
			all_nb_vert[2]++;

			FindCommonEdge(common_point, all_rpf_concave_1_2.rpf[0], all_rpf_concave_1_2.rpf[1]); // 求 1 2 公共边上的点
			commont = 0;  // 求公共边上的点，不在凸面上的那个
			NotInCurveFace(commont, common_point, all_rpf_curve);
			all_rpfs[seed].rpf[0].rpf_vert[all_nb_vert[0]] = common_point[commont];  // 这个点 存入 1 和 2 的rpf里
			all_nb_vert[0]++;
			all_rpfs[seed].rpf[1].rpf_vert[all_nb_vert[1]] = common_point[commont];
			all_nb_vert[1]++;

			FindCommonEdge(common_point, all_rpf_concave_2_3.rpf[0], all_rpf_concave_2_3.rpf[1]); // 求 2 3 公共边上的点
			commont = 0;  // 求公共边上的点，不在凸面上的那个
			NotInCurveFace(commont, common_point, all_rpf_curve);
			all_rpfs[seed].rpf[1].rpf_vert[all_nb_vert[1]] = common_point[commont];  // 这个点 存入 2 和 3 的rpf里
			all_nb_vert[1]++;
			all_rpfs[seed].rpf[2].rpf_vert[all_nb_vert[2]] = common_point[commont];
			all_nb_vert[2]++;

			for (int i = 0; i < 3; i++) {
				all_rpfs[seed].rpf[i].rpf_vert[all_nb_vert[i]] = all_point;
				all_nb_vert[i]++;
			}

			for (int i = 0; i < 3; i++) {
				all_rpfs[seed].rpf[i].nb_vert = all_nb_vert[i];
			}

			ReverseSortFace(seed, nclips, all_rpfs, facets_normal, facets_normal_pitch, facets_id);
		}
		compute_barycenter_of_rpf_GPU(seed, pts, pts_pitch,  all_rpfs, rpf_cell_bary, rpf_cell_bary_pitch);
}


__device__ void compute_rpf_mass(
	int seed, int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass)
{
	float S = 0;
	int cnt = 0;
	for (int index = 0; index < rpfs[seed].length; index++) {
			float cur_s = 0;
			comput_surface_area(rpfs[seed].rpf[index], cur_s);
			S += cur_s;
			if (cur_s != 0) {
				cnt++;
			}
	}
	if (cnt == 2) {
		S = S * 0.9;
	}
	if (cnt == 3) {
		S = S * 0.7;
	}
	rpf_cell_mass[seed] = S * pts_density[seed];
	atomicAdd(rpf_cell_ave_mass, rpf_cell_mass[seed]);
}


__device__ void compute_rpf_mass_2(
	int seed, int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass)
{
	float S = 0;
	int cnt = 0;
	for (int index = 0; index < rpfs[seed].length; index++) {
		float cur_s = 0;
		comput_surface_area(rpfs[seed].rpf[index], cur_s);
		S += cur_s;
		if (cur_s != 0) {
			cnt++;
		}
	}
	if (cnt == 2) {
		S = S * 0.9;
	}
	if (cnt == 3) {
		S = S * 0.7;
	}
	rpf_cell_mass[seed] = S * pts_density[seed];
}
__global__ void compute_rpf_mass_GPU(
	int nbpts, float* pts_density,
	AllRestrictedPowerFaces* all_rpf, float* rpf_cell_mass, float* rpf_cell_ave_mass)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	compute_rpf_mass(seed, nbpts, pts_density, all_rpf, rpf_cell_mass, rpf_cell_ave_mass);
}

__global__ void compute_rpf_mass_GPU_2(
	int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	compute_rpf_mass_2(seed, nbpts, pts_density, rpfs, rpf_cell_mass);
}

__global__ void compute_mass_error(int nbpts, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;
	
	float ave_mass = rpf_cell_ave_mass[0] / nbpts;
	float temp = fabs(rpf_cell_mass[seed] - ave_mass);

	atomicAdd(mass_error, temp);
}

__device__ void compute_weight(int seed, int nbpts, float* pts_weights, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error, float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch)
{
	int j = pts_knn[seed + pts_knn_pitch];
	float d = sqrtf((pts[seed] - pts[j])*(pts[seed] - pts[j]) +
		(pts[seed + pts_pitch] - pts[j + pts_pitch])*(pts[seed + pts_pitch] - pts[j + pts_pitch]) +
		(pts[seed + 2 * pts_pitch] - pts[j + 2 * pts_pitch])*(pts[seed + 2 * pts_pitch] - pts[j + 2 * pts_pitch]));
	
	float mass = rpf_cell_ave_mass[0] / nbpts;
	float m = mass / 25;
	float w = weight_step_length * d;  //10-0.001     //0.12   0.16   0.29/5/5000         0.16/10/10000
	float S = rpf_cell_mass[seed] - mass;
	pts_weights[seed] -= (S / m) * w;
	if (pts_weights[seed] < 0.1 * d) pts_weights[seed] = 0.1 * d;

	
}
__global__ void compute_weight_GPU(int nbpts, float* pts_weights, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error, float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	compute_weight(seed, nbpts, pts_weights, rpf_cell_mass, rpf_cell_ave_mass, mass_error, pts, pts_pitch, pts_knn, pts_knn_pitch);

}

__global__ void compute_weight_2_GPU(int nbpts, float* pts_weight, float* pts_weight_2, int* pts_knn, size_t pts_knn_pitch, AllRestrictedPowerFaces* rpfs, 
	float* rpf_cell_mass, float* mass_error, float* pts, size_t pts_pitch)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	int K = 16;
	float weight = 0;
	int has_empty = 0;
	int all_empty = 1;
	/*for (int index = 0; index < rpfs[seed].length; index++) {
		if (rpfs[seed].rpf[index].nb_vert < 3) {
			has_empty = 1;
		}
	}*/

	for (int index = 0; index < rpfs[seed].length; index++) {
		if (rpfs[seed].rpf[index].nb_vert >= 3) {
			all_empty = 0;
		}
	}
	/*if (has_empty == 1 && all_empty == 0) {
		for (int v = 0; v <= 8; ++v)
		{
			int idx = seed + v * pts_knn_pitch;
			int z = pts_knn[idx];
			weight += pts_weight[z];
		}
		pts_weight_2[seed] = weight / (8 + 1);
	}*/
	if (all_empty == 1) {
		for (int v = 0; v < K; ++v)
		{
			int idx = seed + v * pts_knn_pitch;
			int z = pts_knn[idx];
			if (weight <= pts_weight[z]) weight = pts_weight[z];
		}
		pts_weight_2[seed] = weight;
		
	}
	if(all_empty == 0 && has_empty == 0) {
		pts_weight_2[seed] = pts_weight[seed];
		
	}
	/*if (rpf_cell_mass[seed] == 0) {
		printf("seed %d v %f %f %f weight: %f mass: %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch], pts_weight_2[seed], rpf_cell_mass[seed]);
	}*/
	/*if (seed == 25) {
		printf("seed %d v %f %f %f weight: %f mass: %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch], pts_weight_2[seed], rpf_cell_mass[seed]);
	}*/
	/*if (seed == 5628) {
		printf("seed %d v %f %f %f  weight: %f mass: %f \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch], pts_weight_2[seed], rpf_cell_mass[seed]);
	}*/
}


__global__ void load_rpf_data(int nbpts, AllRestrictedPowerFaces* rpfs,
	float* rpf_vert_data, size_t rpfs_vert_data_pitch, int* rpf_vert_count) {
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;
	// number of rpf vertices
	int cur_rpf = 0;
	for (int index = 0; index < rpfs[seed].length; index++) {
		int vert_count = rpfs[seed].rpf[index].nb_vert;
		if (vert_count > 0) {

			int cur_rpf = seed * F2F + index;  // 当前到全部的rpf里的第几个
			rpf_vert_count[cur_rpf] = vert_count;
			// rpf vertices 这只是一个rpf  但是我们现在是一个rpf的数组
			float* rpf_vert_data_begin_x = rpf_vert_data + cur_rpf * _MAX_RPF_;
			float* rpf_vert_data_begin_y = rpf_vert_data_begin_x + rpfs_vert_data_pitch; // _MAX_RPF_ * nbpts * F2F, 3
			float* rpf_vert_data_begin_z = rpf_vert_data_begin_x + 2 * rpfs_vert_data_pitch;
			FOR(i, vert_count) {
				rpf_vert_data_begin_x[i] = rpfs[seed].rpf[index].rpf_vert[i].x;
				rpf_vert_data_begin_y[i] = rpfs[seed].rpf[index].rpf_vert[i].y;
				rpf_vert_data_begin_z[i] = rpfs[seed].rpf[index].rpf_vert[i].z;
			}
		}
	}

}

__device__ void nearest_projection_based_on_vertex(int seed, float* vert, size_t vert_pitch,
	int* idx, size_t idx_pitch, int* facet, int* vertices_to_facets_dev, int* fsize, float* pts, size_t pts_pitch,
	int knn_idx, float4 pt_rpf_bary, float4& project_facet_pt, float& project_facet_dis) {
	int count_faces_begin = 0;
	int count_faces_end = fsize[knn_idx];

	if (knn_idx > 0) {
		 count_faces_begin  = fsize[knn_idx - 1];
		 count_faces_end = fsize[knn_idx];
	}
	
	float4 cur_pt;
	for (int i = count_faces_begin; i < count_faces_end; i++) {

		// current vertex facets
		int cur_pts_face_id = facet[i];
		if (cur_pts_face_id < 0)
			break;
			
		// current facet (three vertices ids)
		int v1_id = idx[cur_pts_face_id];
		int v2_id = idx[cur_pts_face_id + idx_pitch];
		int v3_id = idx[cur_pts_face_id + 2 * idx_pitch];

		// origin facet vertices
		float3 vertices[3];
		vertices[0] = { vert[v1_id], vert[v1_id + vert_pitch], vert[v1_id + 2 * vert_pitch] };
		vertices[1] = { vert[v2_id], vert[v2_id + vert_pitch], vert[v2_id + 2 * vert_pitch] };
		vertices[2] = { vert[v3_id], vert[v3_id + vert_pitch], vert[v3_id + 2 * vert_pitch] };

		//求当原始面的面积，如果面积太小，就不投影到这个面了
			float3 AB = { vertices[1].x - vertices[0].x, vertices[1].y - vertices[0].y, vertices[1].z - vertices[0].z };
			float3 AC = { vertices[2].x - vertices[0].x, vertices[2].y - vertices[0].y, vertices[2].z - vertices[0].z };
			float3 result;
			result.x = AB.y * AC.z - AB.z * AC.y;
			result.y = AB.z * AC.x - AB.x * AC.z;
			result.z = AB.x * AC.y - AB.y * AC.x;
			float area = 0.5 * sqrt(result.x * result.x + result.y * result.y + result.z * result.z);
			
			if (area > 1) {
				// origin facet plane
				float4 plane = tri2plane(vertices); // 平面的点法
				cur_pt = project_on_plane(pt_rpf_bary, plane);

				// judge whether the point is located in the facet triangle, if not, ingorning this projection
				if (point_on_plane(cur_pt, vertices)) {	// projected inside the triangle

					float cur_dis = sqrt((cur_pt.x - pt_rpf_bary.x) * (cur_pt.x - pt_rpf_bary.x) + (cur_pt.y - pt_rpf_bary.y) * (cur_pt.y - pt_rpf_bary.y) + (cur_pt.z - pt_rpf_bary.z) * (cur_pt.z - pt_rpf_bary.z));

					if (cur_dis < project_facet_dis) {
						project_facet_pt = cur_pt;
						project_facet_dis = cur_dis;
						vertices_to_facets_dev[seed] = cur_pts_face_id;
					}
			}
		}
			//if (area < 0.05) {// todo 输出空的三角面片
			//	printf("area %f seed %d v %f %f %f\n", area, seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
			//}
	}
}
__global__ void update_pts_by_origin_mesh_points(int nbpts, int nbvert, int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch, int* facet, int* vertices_to_facets_dev, int* fsize,
	float* pts, size_t pts_pitch, float* pts_normal, size_t pts_normal_pitch, float* normal, size_t normal_pitch,
	float* pts_rpf_bary, size_t pts_rpf_bary_pitch,
	int* pts_rpf_bary_2_vert_knn, size_t pts_rpf_bary_2_vert_knn_pitch,
	float* pts_bary_dis_error) {

	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	// current rpf barycenter
	float4 pt_rpf_bary = { pts_rpf_bary[seed], pts_rpf_bary[seed + pts_rpf_bary_pitch],
		pts_rpf_bary[seed + 2 * pts_rpf_bary_pitch], 1 };

	float project_facet_dis = FLT_MAX;
	float4 project_facet_pt = { pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch] };
	float di, dj;
	float xi = pts_normal[seed], yi = pts_normal[seed + pts_normal_pitch], zi = pts_normal[seed + 2 * pts_normal_pitch];
	di = sqrtf(xi * xi + yi * yi + zi * zi);
	for (int v = 0; v < _NEAREST_K_; ++v) {
		int knn_idx = pts_rpf_bary_2_vert_knn[seed + v * pts_rpf_bary_2_vert_knn_pitch];
		float xj = normal[knn_idx], yj = normal[knn_idx + normal_pitch], zj = normal[knn_idx + 2 * normal_pitch];
		dj = sqrtf(xj * xj + yj * yj + zj * zj);
		if (di > 0 && dj > 0 && (di * dj) > 0)
		{
			float a = (xi * xj + yi * yj + zi * zj) / (di * dj);
			//if (a < 0.56 ) continue;

			nearest_projection_based_on_vertex(seed, vert, vert_pitch, idx, idx_pitch, facet, vertices_to_facets_dev, fsize, pts, pts_pitch,
				knn_idx, pt_rpf_bary, project_facet_pt, project_facet_dis);
		}
	}

	// compute distance between barycenter and project point
	pts_bary_dis_error[seed] = sqrt((project_facet_pt.x - pts[seed]) * (project_facet_pt.x - pts[seed])
		+ (project_facet_pt.y - pts[seed + pts_pitch]) * (project_facet_pt.y - pts[seed + pts_pitch])
		+ (project_facet_pt.z - pts[seed + 2 * pts_pitch]) * (project_facet_pt.z - pts[seed + 2 * pts_pitch]));

		// update current sampling point
	pts[seed] = project_facet_pt.x;
	pts[seed + pts_pitch] = project_facet_pt.y;
	pts[seed + 2 * pts_pitch] = project_facet_pt.z;


}


__global__ void max_approximation_error(int nbpts, float* error) {

	int tid = threadIdx.x;
	int idof = blockIdx.x * blockDim.x;
	int idx = tid + idof;
	extern __shared__ float temp[];
	if (idx >= nbpts)
		return;

	temp[tid] = error[idx];
	unsigned int bi = 0;
	for (int s = 1; s < blockDim.x; s = (s << 1)) {
		unsigned int kid = tid << (bi + 1);
		if ((kid + s) >= blockDim.x || (idof + kid + s) >= nbpts)
			break;
		temp[kid] = temp[kid] > temp[kid + s] ? temp[kid] : temp[kid + s];
		++bi;
		__syncthreads();
	}
	if (tid == 0)
		error[blockIdx.x] = temp[0];
}

__global__ void estimation_point_cloud_normal_and_density_on_gpu(int nbpts, int nbpv, float* vert, size_t vert_pitch, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density,
	int* pts_knn, size_t pts_knn_pitch, int* pts_knn_2, size_t pts_knn_2_pitch, float* normal, size_t normal_pitch, float* density)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;

	int j = pts_knn[seed + pts_knn_pitch];

	float d1 = sqrtf((pts[seed] - pts[j]) * (pts[seed] - pts[j]) +
		(pts[seed + pts_pitch] - pts[j + pts_pitch]) * (pts[seed + pts_pitch] - pts[j + pts_pitch]) +
		(pts[seed + 2 * pts_pitch] - pts[j + 2 * pts_pitch]) * (pts[seed + 2 * pts_pitch] - pts[j + 2 * pts_pitch]));

	float xi = (normal[pts_knn_2[seed]] + normal[pts_knn_2[seed + pts_knn_2_pitch]] + normal[pts_knn_2[seed + 2 * pts_knn_2_pitch]]) / 3,
		yi = (normal[pts_knn_2[seed] + normal_pitch] + normal[pts_knn_2[seed + pts_knn_2_pitch] + normal_pitch] + normal[pts_knn_2[seed + 2 * pts_knn_2_pitch] + normal_pitch]) / 3,
		zi = (normal[pts_knn_2[seed] + 2 * normal_pitch] + normal[pts_knn_2[seed + pts_knn_2_pitch] + 2 * normal_pitch] + normal[pts_knn_2[seed + 2 * pts_knn_2_pitch] + 2 * normal_pitch]) / 3;
	if (!(xi >= 0) && !(xi < 0))
	{
		printf("x1=%f, x2=%f, x3=%f\n", normal[pts_knn_2[seed]], normal[pts_knn_2[seed + pts_knn_2_pitch]], normal[pts_knn_2[seed + 2 * pts_knn_2_pitch]]);
	}
	float di = sqrtf(xi * xi + yi * yi + zi * zi);

	float xj, yj, zj;
	float d2, dj, dis = 0;

	int n1 = 0, n2 = 0;

	float normalx = 0, normaly = 0, normalz = 0, Density = 0;
	for (int v = 0; v < _K_; ++v)
	{
		int idx = seed + v * pts_knn_2_pitch;
		int z = pts_knn_2[idx];
		d2 = sqrtf((pts[seed] - vert[z]) * (pts[seed] - vert[z]) +
			(pts[seed + pts_pitch] - vert[z + vert_pitch]) * (pts[seed + pts_pitch] - vert[z + vert_pitch]) +
			(pts[seed + 2 * pts_pitch] - vert[z + 2 * vert_pitch]) * (pts[seed + 2 * pts_pitch] - vert[z + 2 * vert_pitch]));

		if (d2 < d1)
		{
			n1++;
			xj = normal[z], yj = normal[z + normal_pitch], zj = normal[z + 2 * normal_pitch];
			dj = sqrtf(xj * xj + yj * yj + zj * zj);
			if (di > 0 && dj > 0 && (di * dj) > 0)
			{
				float a = acosf((xi * xj + yi * yj + zi * zj) / (di * dj)) * (180 / PI);
				if (a > 60) n2++;
				else if (a >= 0)
				{
					float d1d2 = (d1 - d2) * (d1 - d2);
					dis += d1d2;
					normalx += d1d2 * normal[z];
					normaly += d1d2 * normal[z + normal_pitch];
					normalz += d1d2 * normal[z + 2 * normal_pitch];
				}
				else n2++;
			}
			else
			{
				n2++;
			}
			Density += density[z];
		}
		else
		{
			break;
		}
	}
	if (n1 == 0 || n1 == n2)
	{
		pts_normal[seed] = xi;
		pts_normal[seed + pts_normal_pitch] = yi;
		pts_normal[seed + 2 * pts_normal_pitch] = zi;
		pts_density[seed] = density[pts_knn_2[seed]] * density[pts_knn_2[seed]];
	}
	else
	{
		pts_normal[seed] = normalx / dis;
		pts_normal[seed + pts_normal_pitch] = normaly / dis;
		pts_normal[seed + 2 * pts_normal_pitch] = normalz / dis;
		Density = Density / (n1);
		pts_density[seed] = Density * Density;
	}
}

bool cmp_density(float a, float b) {
	return a > b;
}

void compute_power_diagram_GPU(
	const std::string model_name,
	const std::vector<float> vertices,
	const std::vector<int> indices,
	const std::vector<int> facets,
	const std::vector<float> normal,
	const std::vector<float> density,
	std::vector<float>& pts,
	std::vector<float>& rpf_bary,
	std::vector<float>& facets_normal,
	std::vector<int> vertices_to_facets,
	std::vector<float> centors_of_facets,
	std::vector<int> f_size,
	int& allCount_faces,
	int& nb_iter,
	bool print_flag
 ){
	cudaSetDevice(0); // specify a device to be used for GPU computation
	
	int nbvert = vertices.size() / 3;
	int nbidx = indices.size() / 3;
	nbpts = pts.size() / 3;
	int nbpv = nbvert / nbpts;
	int nbfacets = facets_normal.size() / 3;
	int nbrpfs = F2F * nbpts;

	//		** allocate memory for  vertices & initialization, only used to search
	//			the nearest point of each barycenter of restricted power face
	float* vert_dev = nullptr;
	size_t vert_pitch = 0, vert_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& vert_dev, &vert_pitch_in_bytes, nbvert * sizeof(float), 3); // x id+pitch 还是x
	cuda_check_error();
	vert_pitch = vert_pitch_in_bytes / sizeof(float);
	cudaMemcpy2D(vert_dev, vert_pitch_in_bytes, vertices.data(), nbvert * sizeof(float),
		nbvert * sizeof(float), 3, cudaMemcpyHostToDevice);
	cuda_check_error();

	//		** allocate memory for indices & initialization		
	int* idx_dev = nullptr;
	size_t idx_pitch = 0, idx_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& idx_dev, &idx_pitch_in_bytes, nbidx * sizeof(int), 3);
	cuda_check_error();
	idx_pitch = idx_pitch_in_bytes / sizeof(int);
	cudaMemcpy2D(idx_dev, idx_pitch_in_bytes, indices.data(), nbidx * sizeof(int),
		nbidx * sizeof(int), 3, cudaMemcpyHostToDevice);
	cuda_check_error();

	//		** allocate memory for facets & initialization
	int* facet_dev = nullptr;
	cudaMalloc((void**)&facet_dev, allCount_faces * sizeof(int));
	cuda_check_error();
	cudaMemcpy(facet_dev, facets.data(), allCount_faces * sizeof(int), cudaMemcpyHostToDevice);
	cuda_check_error();

	float* facets_normal_dev = nullptr;
	size_t facets_normal_pitch = 0, facets_normal_pitch_in_bytes = 0;
	cudaMallocPitch((void**)&facets_normal_dev, &facets_normal_pitch_in_bytes, nbfacets * sizeof(float), 3); // x id+pitch 还是x
	cuda_check_error();
	facets_normal_pitch = facets_normal_pitch_in_bytes / sizeof(float);
	cudaMemcpy2D(facets_normal_dev, facets_normal_pitch_in_bytes, facets_normal.data(), nbfacets * sizeof(float),
		nbfacets * sizeof(float), 3, cudaMemcpyHostToDevice);
	cuda_check_error();

	//		** allocate memory for vertices_to_facets & initialization
	int* vertices_to_facets_dev = nullptr;
	cudaMalloc((void**)&vertices_to_facets_dev, nbpts * sizeof(int));
	cuda_check_error();
	cudaMemcpy(vertices_to_facets_dev, vertices_to_facets.data(), nbpts * sizeof(int), cudaMemcpyHostToDevice);
	cuda_check_error();


	//		** allocate memory for f_size & initialization 每个点连了多少个面
	int* fsize_dev = nullptr;
	cudaMalloc((void**)&fsize_dev, nbvert * sizeof(int));
	cuda_check_error();
	cudaMemcpy(fsize_dev, f_size.data(), nbvert * sizeof(int), cudaMemcpyHostToDevice);
	cuda_check_error();

	//		** allocate memory for the rpf is_concave
	int* is_concave_dev = nullptr;
	cudaMalloc((void**)&is_concave_dev, nbpts * sizeof(int));
	cuda_check_error();
	cudaMemset(is_concave_dev, 0, nbpts * sizeof(int));
	cuda_check_error();

	//		** allocate memory for facet centroids
	float* facet_centroid_dev = nullptr;
	size_t facet_centroid_pitch = 0, facet_centroid_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& facet_centroid_dev, &facet_centroid_pitch_in_bytes, nbidx * sizeof(float), 3);
	cuda_check_error();
	facet_centroid_pitch = facet_centroid_pitch_in_bytes / sizeof(float);

	//		** allocate memory for normal,
	float* normal_dev = nullptr;
	size_t normal_pitch = 0, normal_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& normal_dev, &normal_pitch_in_bytes, nbvert * sizeof(float), 3);
	cuda_check_error();
	normal_pitch = normal_pitch_in_bytes / sizeof(float);
	cudaMemcpy2D(normal_dev, normal_pitch_in_bytes, normal.data(), nbvert * sizeof(float),
		nbvert * sizeof(float), 3, cudaMemcpyHostToDevice);
	cuda_check_error();

	//		** allocate memory for density
	float *density_dev = nullptr;
	cudaMalloc((void**)& density_dev, nbvert * sizeof(float));
	cuda_check_error();
	cudaMemcpy(density_dev, density.data(), nbvert * sizeof(float), cudaMemcpyHostToDevice);
	cuda_check_error();

	//		** allocate memory for sampling points & initialization
	float* pts_dev = nullptr;
	size_t pts_pitch = 0;
	cudaMallocPitch((void**)& pts_dev, &pts_pitch_in_bytes, nbpts * sizeof(float), 3);
	cuda_check_error();
	pts_pitch = pts_pitch_in_bytes / sizeof(float);
	cudaMemcpy2D(pts_dev, pts_pitch_in_bytes, pts.data(), nbpts * sizeof(float),
		nbpts * sizeof(float), 3, cudaMemcpyHostToDevice);
	
	cuda_check_error();

	//		** allocate memory for sampling points normal 
	float* pts_normal_dev = nullptr;
	size_t pts_normal_pitch = 0, pts_normal_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& pts_normal_dev, &pts_normal_pitch_in_bytes, nbpts * sizeof(float), 3);
	cuda_check_error();
	pts_normal_pitch = pts_normal_pitch_in_bytes / sizeof(float);


	//		** allocate memory for sampling points density 
	float* pts_density_dev = nullptr;
	cudaMalloc((void**)& pts_density_dev, nbpts * sizeof(float));
	cuda_check_error();

	//		** allocate memory for sampling points density 2
	float* pts_density_2_dev = nullptr;
	cudaMalloc((void**)& pts_density_2_dev, nbpts * sizeof(float));
	cuda_check_error();


	//		** allocate memory for sampling points weight 
	float* pts_weight_dev = nullptr;
	cudaMalloc((void**)& pts_weight_dev, nbpts * sizeof(float));
	cuda_check_error();

	//		** allocate memory for sampling points weight 
	float* pts_weight_2_dev = nullptr;
	cudaMalloc((void**)& pts_weight_2_dev, nbpts * sizeof(float));
	cuda_check_error();


	//		** allocate memory for sampling points knn
	int* pts_knn_dev = nullptr;
	size_t pts_knn_pitch = 0, pts_knn_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& pts_knn_dev, &pts_knn_pitch_in_bytes, nbpts * sizeof(int), _K_ + 1);
	cuda_check_error();
	pts_knn_pitch = pts_knn_pitch_in_bytes / sizeof(int);

	//		** allocate memory for sampling points knn
	int* pts_knn_2_dev = nullptr;
	size_t pts_knn_2_pitch = 0, pts_knn_2_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& pts_knn_2_dev, &pts_knn_2_pitch_in_bytes, nbpts * sizeof(int), _K_ + 1);
	cuda_check_error();
	pts_knn_2_pitch = pts_knn_2_pitch_in_bytes / sizeof(int);

	//		** allocate memory for power cell
	VoronoiCell* power_cells_dev = nullptr;
	cudaMalloc((void**)& power_cells_dev, nbpts * sizeof(VoronoiCell));
	cuda_check_error();

	//		** allocate memory for restricted power face
	RestrictedPowerFace* rpf_dev = nullptr;
	cudaMalloc((void**)& rpf_dev, nbpts * sizeof(RestrictedPowerFace));
	cuda_check_error();

	AllRestrictedPowerFaces* all_rpf_dev = nullptr;
	cudaMalloc((void**)&all_rpf_dev, nbpts * (F2F * sizeof(AllRestrictedPowerFaces) + sizeof(int)));
	cuda_check_error();

	AllRestrictedPowerFaces* all_rpf_copy_dev = nullptr;
	cudaMalloc((void**)&all_rpf_copy_dev, nbpts* (F2F * sizeof(AllRestrictedPowerFaces) + sizeof(int)));
	cuda_check_error();


	//		** allocate memory for rpfs & initialization (only used to output rpfs)
	std::vector<float> all_rpf_vert(3 * _MAX_RPF_ * nbrpfs, 0);		// rpfs vertices, only used to output  F2F * _MAX_RPF_ * nbpts * sizeof(float)

	float* rpfs_vert_dev = nullptr;
	size_t rpfs_vert_pitch = 0, rpfs_vert_pitch_in_bytes = 0;
	cudaMallocPitch((void**)&rpfs_vert_dev, &rpfs_vert_pitch_in_bytes, _MAX_RPF_* nbrpfs* sizeof(float), 3); //pitch 是一个rpf面的长度  只是用来打印
	cuda_check_error();
	rpfs_vert_pitch = rpfs_vert_pitch_in_bytes / (sizeof(float));
	cudaMemset2D(rpfs_vert_dev, rpfs_vert_pitch_in_bytes, 0.0f, _MAX_RPF_* nbrpfs * sizeof(float), 3);
	cuda_check_error();


	//		** allocate memory for rpf vertices nb & initialization (only used to output rpf)
	std::vector<int> rpf_vert_count(nbrpfs, -1);
	int* rpf_vert_count_dev = nullptr;
	size_t rpf_vert_count_pitch = 0, rpf_vert_count_pitch_in_bytes = 0;
	cudaMalloc((void**)& rpf_vert_count_dev, nbpts* F2F * sizeof(int));
	cuda_check_error();
	cudaMemset(rpf_vert_count_dev, -1, nbpts * F2F * sizeof(int));
	cuda_check_error();

	//		** allocate memory for rpf barycenter
	float* rpf_cell_bary_dev = nullptr;
	size_t rpf_cell_bary_pitch = 0, rpf_cell_bary_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& rpf_cell_bary_dev, &rpf_cell_bary_pitch_in_bytes, nbpts * sizeof(float), 3);
	cuda_check_error();
	rpf_cell_bary_pitch = rpf_cell_bary_pitch_in_bytes / sizeof(float);
	cudaMemset2D(rpf_cell_bary_dev, rpf_cell_bary_pitch_in_bytes, 0, nbpts * sizeof(float), 3);
	cuda_check_error();

	//		** allocate memory for rpf mass
	float* rpf_cell_mass_dev = nullptr;
	cudaMalloc((void**)& rpf_cell_mass_dev, nbpts * sizeof(float));
	cuda_check_error();


	//		** allocate memory for rpf average mass
	float* rpf_cell_ave_mass_dev = nullptr;
	cudaMalloc((void**)& rpf_cell_ave_mass_dev, sizeof(float));
	cuda_check_error();
	cudaMemset(rpf_cell_ave_mass_dev, 0, sizeof(float));
	cuda_check_error();


	//		** allocate memory for rpf bary to origin mesh points & initialization
	int* pts_rpf_bary_2_vert_knn_dev = nullptr;
	size_t pts_rpf_bary_2_vert_knn_pitch = 0, pts_rpf_bary_2_vert_knn_pitch_in_bytes = 0;
	cudaMallocPitch((void**)& pts_rpf_bary_2_vert_knn_dev, &pts_rpf_bary_2_vert_knn_pitch_in_bytes,
		nbpts * sizeof(int), _NEAREST_K_);
	cuda_check_error();
	pts_rpf_bary_2_vert_knn_pitch = pts_rpf_bary_2_vert_knn_pitch_in_bytes / sizeof(int);

	//		** allocate memory for recording the distance of the site and the barycenter of rpf
	float* pts_bary_dis_error_dev = nullptr;
	cudaMalloc((void**)& pts_bary_dis_error_dev, nbpts * sizeof(float));
	cuda_check_error();
	cudaMemset(pts_bary_dis_error_dev, FLT_MAX, nbpts * sizeof(float));
	cuda_check_error();
	//		** allocate memory for mass error
	float* mass_error_dev = nullptr;
	cudaMalloc((void**)& mass_error_dev, sizeof(float));
	cuda_check_error();
	cudaMemset(mass_error_dev, 0, sizeof(float));
	cuda_check_error();

	//		** allocate memory for empty cell
	int* all_empty_cell_dev = nullptr;
	cudaMalloc((void**)&all_empty_cell_dev, sizeof(int));
	cuda_check_error();

	int* has_empty_cell_dev = nullptr;
	cudaMalloc((void**)&has_empty_cell_dev, sizeof(int));
	cuda_check_error();


	clock_t start_time, end_time;
	double normal_computing_time = 0;
	double weight_computing_time = 0;
	double rpf_computing_time = 0;
	double pts_updating_time = 0;

	std::vector<float> pts_normal(3 * nbpts, 0);
	std::vector<float> pts_shadow(3 * nbpts, 0);
	std::vector<float> pts_shadow_weight(nbpts, 0);
	float ave_mass = 0;
	rpf_bary.resize(3 * nbpts, 0);

	float dis_error = FLT_MAX;
	float mass_ave_error = 1000;
	int all_empty_cell;
	int has_empty_cell;

	std::vector<int> k(100, 0);
	std::vector<float> mass_error(nbpts, 0);

	bool record_runtime = true;
	std::string output_runtime = "result/" + model_name + "/" + model_name + "_runtime.csv";
	std::ofstream runtime_record_stream(output_runtime, std::ios::trunc);
	if (record_runtime) {
		runtime_record_stream << "Iter, normal_time, rpf_time, weight_time, updata_time, total_time\n";
		runtime_record_stream << std::setprecision(5) << std::setiosflags(std::ios::fixed);
	}

	compute_centroid_triangle_facet_C(nbidx, vert_dev, vert_pitch, idx_dev, idx_pitch, facet_centroid_dev, facet_centroid_pitch); // 计算原始面的质心 现在并没有用到
	set_weights(nbpts, pts_weight_dev);


	clock_t s = clock();
	for (int i = 0; i < nb_iter; ++i)
	{
		std::cerr << "--------------------  " << i << "  ----------------------" << std::endl;
		if (record_runtime) runtime_record_stream << i << ", ";

		//step 1

		start_time = clock();

		//		* knn
		knn_cuda_global_dev(pts_dev, nbpts, pts_pitch, pts_dev, nbpts, pts_pitch,
		3, _K_ + 1, pts_knn_dev, pts_knn_pitch); // 采样点和采样点的knn
		cuda_check_error();

		knn_cuda_global_dev(vert_dev, nbvert, vert_pitch, pts_dev, nbpts, pts_pitch, 
		3, _K_ + 1, pts_knn_2_dev, pts_knn_2_pitch); //采样点和init的knn
		cuda_check_error();
		estimation_point_cloud_normal_and_density(nbpts, nbpv, vert_dev, vert_pitch, pts_dev, pts_pitch, pts_normal_dev, pts_normal_pitch,
			pts_density_dev, pts_density_2_dev, pts_knn_dev, pts_knn_pitch, pts_knn_2_dev, pts_knn_2_pitch, normal_dev, normal_pitch, density_dev);
		end_time = clock();

		normal_computing_time = (double)(end_time - start_time) / 1000.0;  // 法向量的计算时间
		if (record_runtime)
			runtime_record_stream << normal_computing_time << ", ";

		/*cudaMemcpy2D(pts_normal.data(), nbpts * sizeof(float), pts_normal_dev, pts_normal_pitch_in_bytes,
			nbpts * sizeof(float), 3, cudaMemcpyDeviceToHost);
		cuda_check_error();*/
		/* 输出密度csv
		std::vector<float> density(nbpts);
		cudaMemcpy(density.data(), pts_density_dev, nbpts * sizeof(float), cudaMemcpyDeviceToHost);
		cuda_check_error();
		std::vector<float> density_2(nbpts);
		cudaMemcpy(density_2.data(), pts_density_2_dev, nbpts * sizeof(float), cudaMemcpyDeviceToHost);
		cuda_check_error();
		std::string density_csv = "result/" + model_name + "/" + model_name + "_density_" + std::to_string(i) + ".csv";
		std::ofstream density_file_stream(density_csv, std::ios::trunc);
		for (int i = 0; i < nbpts; ++i) {
			density_file_stream << i << ", " << density[i] << ", " << density_2[i] << ", " << pts_normal[i] << ", " << pts_normal[i + nbpts] << ", " << pts_normal[i + 2 * nbpts] << "\n";
		}*/

		//step 2

		start_time = clock();

		//		* clipping of voronoi cell based on the k nearest neighbor points
		voro_cell_test_GPU_param_C(nbpts, pts_dev, pts_pitch, pts_weight_dev, pts_knn_dev, pts_knn_pitch,
			facets_normal_dev, facets_normal_pitch, vertices_to_facets_dev,
			pts_normal_dev, pts_normal_pitch, pts_density_2_dev, power_cells_dev, octagon_flag); // 传入的是平滑后的密度

		//		* computing restricted power face & its barycenter
		compute_restricted_power_face_on_GPU_C(nbpts, vert_dev, vert_pitch, pts_dev, pts_pitch, pts_knn_dev, pts_knn_pitch, pts_weight_dev, pts_density_2_dev, octagon_flag,
			pts_normal_dev, pts_normal_pitch, facets_normal_dev, facets_normal_pitch, vertices_to_facets_dev, idx_dev, idx_pitch, facet_dev, fsize_dev, power_cells_dev,
			all_rpf_dev, all_rpf_copy_dev, rpf_cell_bary_dev, rpf_cell_bary_pitch, is_concave_dev, facet_centroid_dev, facet_centroid_pitch, nbfacets);
		//		* computing rfp mass
		compute_restricted_power_face_mass_on_GPU(nbpts, pts_density_2_dev, all_rpf_dev, rpf_cell_mass_dev, rpf_cell_ave_mass_dev, mass_error_dev);    // 面积 * 密度 = 质量

		end_time = clock();
		rpf_computing_time = (double)(end_time - start_time) / 1000.0;
		if (record_runtime)
			runtime_record_stream << rpf_computing_time << ", ";

		start_time = clock();
		int t = i / 2;
		for (int j = 0; j < t; ++j)
		{
			compute_weight_on_GPU(nbpts, pts_weight_dev, pts_weight_2_dev, all_rpf_dev, rpf_cell_mass_dev, rpf_cell_ave_mass_dev, mass_error_dev, pts_dev, pts_pitch, pts_knn_dev, pts_knn_pitch);
			// 输出权重csv
			/*std::vector<float> weight(nbpts);
			cudaMemcpy(weight.data(), pts_weight_dev, nbpts * sizeof(float), cudaMemcpyDeviceToHost);
			cuda_check_error();
			std::vector<float> weight_2(nbpts);
			cudaMemcpy(weight_2.data(), pts_weight_2_dev, nbpts * sizeof(float), cudaMemcpyDeviceToHost);
			cuda_check_error();
			std::string weight_csv = "result/" + model_name + "/" + model_name + "_weight_" + std::to_string(j) + ".csv";
			std::ofstream weight_file_stream(weight_csv, std::ios::trunc);
			for (int z = 0; z < nbpts; ++z) {
				weight_file_stream << z << ", " << weight[z] << ", " << weight_2[z] << ", " << pts_normal[z] << ", " << pts_normal[z + nbpts] << ", " << pts_normal[z + 2 * nbpts] << "\n";
			}*/


			//		* clipping of voronoi cell based on the k nearest neighbor points
			voro_cell_test_GPU_param_C(nbpts, pts_dev, pts_pitch, pts_weight_dev, pts_knn_dev, pts_knn_pitch,
				facets_normal_dev, facets_normal_pitch, vertices_to_facets_dev,
				pts_normal_dev, pts_normal_pitch, pts_density_2_dev, power_cells_dev, octagon_flag);

			//		* computing restricted power face & its barycenter
			compute_restricted_power_face_on_GPU_C(nbpts, vert_dev, vert_pitch, pts_dev, pts_pitch, pts_knn_dev, pts_knn_pitch, pts_weight_dev, pts_density_2_dev, octagon_flag,
				pts_normal_dev, pts_normal_pitch, facets_normal_dev, facets_normal_pitch, vertices_to_facets_dev, idx_dev, idx_pitch, facet_dev, fsize_dev, power_cells_dev,
				all_rpf_dev, all_rpf_copy_dev, rpf_cell_bary_dev, rpf_cell_bary_pitch, is_concave_dev, facet_centroid_dev, facet_centroid_pitch, nbfacets);

			//		* computing rfp mass
			compute_restricted_power_face_mass_on_GPU_2(nbpts, pts_density_2_dev, all_rpf_dev, rpf_cell_mass_dev, rpf_cell_ave_mass_dev, mass_error_dev);
			compute_empty_cell(nbpts, all_rpf_dev, all_empty_cell_dev, has_empty_cell_dev, pts_dev, pts_pitch);  // rpf的点的数目小于3 就是空cell
			cudaMemcpy(&ave_mass, rpf_cell_ave_mass_dev, sizeof(float), cudaMemcpyDeviceToHost);
			cudaMemcpy(&mass_ave_error, mass_error_dev, sizeof(float), cudaMemcpyDeviceToHost);
			cudaMemcpy(&all_empty_cell, all_empty_cell_dev, sizeof(int), cudaMemcpyDeviceToHost);
			cudaMemcpy(&has_empty_cell, has_empty_cell_dev, sizeof(int), cudaMemcpyDeviceToHost);
			mass_ave_error = mass_ave_error / nbpts;
			if (all_empty_cell == 0 && has_empty_cell == 0  && mass_ave_error < ave_mass / (nbpts * Er * 2))
			{
				printf("nb_iter=%d\n", j);
				break;
			}
		}
		end_time = clock();
		weight_computing_time = (double)(end_time - start_time) / 1000.0;
		if (record_runtime)
			runtime_record_stream << weight_computing_time << ", ";
		printf("m=%f\n", ave_mass / (nbpts * 25));
		printf("mass_ave_error=%f\n", mass_ave_error);  // 质量误差累积有多少


		//step 3
		start_time = clock();
		knn_cuda_global_dev(vert_dev, nbvert, vert_pitch, rpf_cell_bary_dev, nbpts, rpf_cell_bary_pitch,
			3, _NEAREST_K_, pts_rpf_bary_2_vert_knn_dev, pts_rpf_bary_2_vert_knn_pitch);
		cuda_check_error();
		update_pts_by_origin_mesh_points_C(nbpts, nbvert, nbidx,
			vert_dev, vert_pitch, idx_dev, idx_pitch, facet_dev, vertices_to_facets_dev, fsize_dev,
			pts_dev, pts_pitch, pts_normal_dev, pts_normal_pitch, normal_dev, normal_pitch,
			rpf_cell_bary_dev, rpf_cell_bary_pitch,
			pts_rpf_bary_2_vert_knn_dev, pts_rpf_bary_2_vert_knn_pitch, pts_bary_dis_error_dev);
		end_time = clock();

		pts_updating_time = (double)(end_time - start_time) / 1000.0;
		if (record_runtime) {
			runtime_record_stream << pts_updating_time << ", ";
			runtime_record_stream << normal_computing_time + rpf_computing_time + weight_computing_time + pts_updating_time << "\n";
		}


		knn_cuda_global_dev(pts_dev, nbpts, pts_pitch, pts_dev, nbpts, pts_pitch,
			3, _K_ + 1, pts_knn_dev, pts_knn_pitch); // 采样点和采样点的knn
		cuda_check_error();
		knn_cuda_global_dev(vert_dev, nbvert, vert_pitch, pts_dev, nbpts, pts_pitch,
			3, _K_ + 1, pts_knn_2_dev, pts_knn_2_pitch); //采样点和init的knn
		cuda_check_error();
		estimation_point_cloud_normal_and_density(nbpts, nbpv, vert_dev, vert_pitch, pts_dev, pts_pitch, pts_normal_dev, pts_normal_pitch,
			pts_density_dev, pts_density_2_dev, pts_knn_dev, pts_knn_pitch, pts_knn_2_dev, pts_knn_2_pitch, normal_dev, normal_pitch, density_dev);

		// //输出密度csv
		//std::vector<float> density(nbpts);
		//cudaMemcpy(density.data(), pts_density_dev, nbpts * sizeof(float), cudaMemcpyDeviceToHost);
		//cuda_check_error();
		//std::vector<float> density_2(nbpts);
		//cudaMemcpy(density_2.data(), pts_density_2_dev, nbpts * sizeof(float), cudaMemcpyDeviceToHost);
		//cuda_check_error();
		//std::string density_csv = "result/" + model_name + "/" + model_name + "_density_" + std::to_string(i) + ".csv";
		//std::ofstream density_file_stream(density_csv, std::ios::trunc);
		//for (int i = 0; i < nbpts; ++i) {
		//	density_file_stream << i << ", " << density[i] << ", " << density_2[i] << ", " << pts_normal[i] << ", " << pts_normal[i + nbpts] << ", " << pts_normal[i + 2 * nbpts] << "\n";
		//}

		//compute_weight_on_GPU(nbpts, pts_weight_dev, pts_weight_2_dev, all_rpf_dev, rpf_cell_mass_dev, rpf_cell_ave_mass_dev, mass_error_dev, pts_dev, pts_pitch, pts_knn_dev, pts_knn_pitch);

		// step 4
		compute_max_approximation_error(nbpts, pts_bary_dis_error_dev);
		cudaMemcpy(&dis_error, pts_bary_dis_error_dev, sizeof(float), cudaMemcpyDeviceToHost);
		cuda_check_error();

		dis_error /= 1000.0;
		/*if (record_runtime)
			runtime_record_stream << dis_error << "\n";*/

		std::cerr << "dis_error = " << dis_error << std::endl;
		std::cerr << std::endl;

		voro_cell_test_GPU_param_C(nbpts, pts_dev, pts_pitch, pts_weight_dev, pts_knn_dev, pts_knn_pitch,
			facets_normal_dev, facets_normal_pitch, vertices_to_facets_dev,
			pts_normal_dev, pts_normal_pitch, pts_density_2_dev, power_cells_dev, octagon_flag);

		//			* computing restricted power face & its barycenter
		compute_restricted_power_face_on_GPU_C(nbpts, vert_dev, vert_pitch, pts_dev, pts_pitch, pts_knn_dev, pts_knn_pitch, pts_weight_dev, pts_density_2_dev, octagon_flag,
			pts_normal_dev, pts_normal_pitch, facets_normal_dev, facets_normal_pitch, vertices_to_facets_dev, idx_dev, idx_pitch, facet_dev, fsize_dev, power_cells_dev,
			all_rpf_dev, all_rpf_copy_dev, rpf_cell_bary_dev, rpf_cell_bary_pitch, is_concave_dev, facet_centroid_dev, facet_centroid_pitch, nbfacets);
		//			* computing rfp mass

		compute_restricted_power_face_mass_on_GPU(nbpts, pts_density_2_dev, all_rpf_dev, rpf_cell_mass_dev, rpf_cell_ave_mass_dev, mass_error_dev);    // 面积 * 密度 = 质量
		compute_empty_cell(nbpts, all_rpf_dev, all_empty_cell_dev, has_empty_cell_dev, pts_dev, pts_pitch);  // rpf的点的数目小于3 就是空cell
		/*cudaMemcpy(&ave_mass, rpf_cell_ave_mass_dev, sizeof(float), cudaMemcpyDeviceToHost);
		cudaMemcpy(&mass_ave_error, mass_error_dev, sizeof(float), cudaMemcpyDeviceToHost);*/
		cudaMemcpy(&all_empty_cell, all_empty_cell_dev, sizeof(int), cudaMemcpyDeviceToHost);
		cudaMemcpy(&has_empty_cell, has_empty_cell_dev, sizeof(int), cudaMemcpyDeviceToHost);
		printf("all_empty_cell=%d, has_empty_cell=%d\n", all_empty_cell, has_empty_cell);

		/*-------------------------------------------------------------------------------------------
	 OUTPUT FOR RPF IN PREVIOUS STEP
	-------------------------------------------------------------------------------------------*/
		if (print_flag) {
			//int* multiRpf_id;
			cudaMemset2D(rpfs_vert_dev, rpfs_vert_pitch_in_bytes, 0.0f, _MAX_RPF_ * nbrpfs * sizeof(float), 3);
			cudaMemset(rpf_vert_count_dev, -1, nbpts * F2F * sizeof(int));
			cuda_check_error();

			load_rpf_data_for_output_C(nbpts, all_rpf_dev, rpfs_vert_dev, rpfs_vert_pitch, rpf_vert_count_dev);
			cudaMemcpy2D(all_rpf_vert.data(), _MAX_RPF_ * nbrpfs * sizeof(float), rpfs_vert_dev, rpfs_vert_pitch_in_bytes,
				_MAX_RPF_ * nbrpfs * sizeof(float), 3, cudaMemcpyDeviceToHost);
			cuda_check_error();
			cudaMemcpy(rpf_vert_count.data(), rpf_vert_count_dev, nbrpfs * sizeof(int), cudaMemcpyDeviceToHost);
			cuda_check_error();

			std::string out_model = "result/" + model_name + "/" + model_name + "_iter_" + std::to_string(i) + ".obj";
			print_rpf_to_obj_file(out_model, nbpts * F2F, all_rpf_vert, rpf_vert_count);

			cudaMemcpy2D(pts.data(), nbpts * sizeof(float), pts_dev, pts_pitch_in_bytes,
				nbpts * sizeof(float), 3, cudaMemcpyDeviceToHost);
			cuda_check_error();
			std::string pts_csv = "result/" + model_name + "/" + model_name + "_pts_" + std::to_string(i) + ".obj";
			std::ofstream pts_file_stream(pts_csv, std::ios::trunc);
			for (int i = 0; i < nbpts; ++i) {
				pts_file_stream << "v " << pts[i] << " " << pts[i + nbpts] << " " << pts[i + 2 * nbpts] << "\n";
			}
		}

		//printf()
		mass_ave_error = mass_ave_error / nbpts;
		/*printf("ave_mass %f ave_mass / (nbpts * Er): %f \n", ave_mass, ave_mass / (nbpts * Er));
		printf("mass_ave_error: %f \n", mass_ave_error);*/
		if (dis_error < _TERMINATE_EPSILON_  && has_empty_cell == 0) {
			/*break;
	}*/
	/*if (all_empty_cell == 0 && has_empty_cell == 0 && mass_ave_error < ave_mass / (nbpts * Er))
		{*/
			if (print_flag) {
				cudaMemset2D(rpfs_vert_dev, rpfs_vert_pitch_in_bytes, 0.0f, _MAX_RPF_* nbrpfs * sizeof(float), 3);
				cudaMemset(rpf_vert_count_dev, -1, nbpts* F2F * sizeof(int));
				load_rpf_data_for_output_C(nbpts, all_rpf_dev, rpfs_vert_dev, rpfs_vert_pitch, rpf_vert_count_dev);
				cudaMemcpy2D(all_rpf_vert.data(), _MAX_RPF_ * nbrpfs * sizeof(float),
					rpfs_vert_dev, rpfs_vert_pitch_in_bytes,
					_MAX_RPF_ * nbrpfs * sizeof(float), 3, cudaMemcpyDeviceToHost);
				cuda_check_error();
				cudaMemcpy(rpf_vert_count.data(), rpf_vert_count_dev, nbrpfs * sizeof(int), cudaMemcpyDeviceToHost);
				cuda_check_error();

				std::string out_model = "result/" + model_name + "/" + model_name + "_last_iter_" + std::to_string(i) + ".obj";
				print_rpf_to_obj_file(out_model, nbrpfs, all_rpf_vert, rpf_vert_count);
			}
			cudaMemcpy2D(pts.data(), nbpts * sizeof(float), pts_dev, pts_pitch_in_bytes,
				nbpts * sizeof(float), 3, cudaMemcpyDeviceToHost);
			cuda_check_error();
			std::string pts_csv = "result/" + model_name + "/" + model_name + "_last_cell_pts_" + std::to_string(i) + ".obj";
			std::ofstream pts_file_stream(pts_csv, std::ios::trunc);
			for (int i = 0; i < nbpts; ++i) {
				pts_file_stream << "v " << pts[i] << " " << pts[i + nbpts] << " " << pts[i + 2 * nbpts] << "\n";
			}
			//printf("nb_iter=%d\n", i);
			break;
		}
		if (i == nb_iter - 1)
		{
			if (print_flag) {
				cudaMemset2D(rpfs_vert_dev, rpfs_vert_pitch_in_bytes, 0.0f, _MAX_RPF_ * nbrpfs * sizeof(float), 3);
				cudaMemset(rpf_vert_count_dev, -1, nbpts* F2F * sizeof(int));
				load_rpf_data_for_output_C(nbpts, all_rpf_dev, rpfs_vert_dev, rpfs_vert_pitch, rpf_vert_count_dev);
				for (int test = 0; test < _MAX_RPF_ * nbrpfs; test++) {

				}
				cudaMemcpy2D(all_rpf_vert.data(),  _MAX_RPF_ * nbrpfs * sizeof(float),
					rpfs_vert_dev, rpfs_vert_pitch_in_bytes,
					_MAX_RPF_ * nbrpfs * sizeof(float), 3, cudaMemcpyDeviceToHost);
				cuda_check_error();
				cudaMemcpy(rpf_vert_count.data(), rpf_vert_count_dev, nbrpfs * sizeof(int), cudaMemcpyDeviceToHost);
				cuda_check_error();

				std::string out_model = "result/" + model_name + "/" + model_name + "_last_iter_" + std::to_string(i) + ".obj";
				print_rpf_to_obj_file(out_model, nbpts* F2F, all_rpf_vert, rpf_vert_count);
			}
			cudaMemcpy2D(pts.data(), nbpts * sizeof(float), pts_dev, pts_pitch_in_bytes,
				nbpts * sizeof(float), 3, cudaMemcpyDeviceToHost);
			cuda_check_error();
			std::string pts_csv = "result/" + model_name + "/" + model_name + "_last_cell_pts_" + std::to_string(i) + ".obj";
			std::ofstream pts_file_stream(pts_csv, std::ios::trunc);
			for (int i = 0; i < nbpts; ++i) {
				pts_file_stream << "v " << pts[i] << " " << pts[i + nbpts] << " " << pts[i + 2 * nbpts] << "\n";
			}
		}

	}
	clock_t e = clock();
	printf("time = %f\n", (float)(e - s) / 1000);

	std::string nontarget_mass_csv = "result/" + model_name + "/" + model_name + "_nontarget_mass" + ".csv";
	std::ofstream nontarget_mass_file_stream(nontarget_mass_csv, std::ios::trunc);
	for (int i = 0; i < 100; ++i)
	{
		nontarget_mass_file_stream << k[i] << "\n";
	}

	cudaMemcpy2D(pts.data(), nbpts * sizeof(float), pts_dev, pts_pitch_in_bytes,
		nbpts * sizeof(float), 3, cudaMemcpyDeviceToHost);
	cuda_check_error();

	cudaFree(vert_dev);
	cudaFree(idx_dev);
	cudaFree(facet_dev);
	cudaFree(facets_normal_dev);
	cudaFree(vertices_to_facets_dev);
	cudaFree(fsize_dev);
	cudaFree(is_concave_dev);
	cudaFree(facet_centroid_dev);
	cudaFree(normal_dev);
	cudaFree(density_dev);
	cudaFree(pts_dev);
	cudaFree(pts_density_dev);
	cudaFree(pts_density_2_dev);
	cudaFree(pts_weight_dev);
	cudaFree(pts_weight_2_dev);
	cudaFree(pts_normal_dev);
	cudaFree(pts_knn_dev);
	cudaFree(pts_knn_2_dev);
	cudaFree(power_cells_dev);
	cudaFree(rpf_dev);
	cudaFree(all_rpf_dev);
	cudaFree(all_rpf_copy_dev);
	cudaFree(rpfs_vert_dev);
	cudaFree(rpf_vert_count_dev);
	cudaFree(rpf_cell_bary_dev);
	cudaFree(rpf_cell_mass_dev);
	cudaFree(rpf_cell_ave_mass_dev);
	cudaFree(pts_rpf_bary_2_vert_knn_dev);
	cudaFree(pts_bary_dis_error_dev);
	cudaFree(mass_error_dev);
	cudaFree(all_empty_cell_dev);
	cudaFree(has_empty_cell_dev);
}

extern "C" void compute_centroid_triangle_facet_C(int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch,
	float* facet_centroid, size_t facet_centroid_pitch) {

	compute_centroid_triangle_facet << <nbidx / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> > (nbidx,
		vert, vert_pitch, idx, idx_pitch, facet_centroid, facet_centroid_pitch);
	cuda_check_error();
}

extern "C" void voro_cell_test_GPU_param_C(
	int nbpts, float* pts, size_t pts_pitch, float* pts_weights, int* pts_knn, size_t pts_knn_pitch,
	float* facets_normal, size_t facets_normal_pitch, int*  vertices_to_facets,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density, VoronoiCell* voronoi_cells, bool flag) {

	voro_cell_test_GPU_param << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> > (nbpts,
		pts, pts_pitch, pts_weights,  pts_knn, pts_knn_pitch,
		facets_normal, facets_normal_pitch, vertices_to_facets,
		pts_normal, pts_normal_pitch, pts_density, voronoi_cells, flag);
	cuda_check_error();
}

extern "C" void compute_restricted_power_face_on_GPU_C(int nbpts, float* vert, size_t vert_pitch,
	float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch, float* pts_weights, float* pts_density, bool flag,
	float* pts_normal, size_t pts_normal_pitch, float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets, int* idx, size_t idx_pitch, int*  facet, int* fsize, 
	VoronoiCell* voronoi_cells, AllRestrictedPowerFaces* all_rpfs, AllRestrictedPowerFaces* all_rpf_copy, float* rpf_cell_bary, size_t rpf_cell_bary_pitch, 
	int* is_concave, float* facet_centroid, size_t facet_centroid_pitch, int nbfacets) {

	// compute restricted power face
	compute_restricted_power_face_on_GPU << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> > (nbpts, vert, vert_pitch, 
		pts, pts_pitch, pts_knn, pts_knn_pitch, pts_weights, pts_density, flag,
		pts_normal, pts_normal_pitch, facets_normal, facets_normal_pitch, vertices_to_facets, idx, idx_pitch, facet, fsize,
		voronoi_cells, all_rpfs, all_rpf_copy, rpf_cell_bary, rpf_cell_bary_pitch, is_concave, facet_centroid, facet_centroid_pitch, nbfacets);
	cuda_check_error();
}


void compute_restricted_power_face_mass_on_GPU(
	int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error)
{
	cudaMemset(rpf_cell_ave_mass, 0, sizeof(float));
	cudaMemset(mass_error, 0, sizeof(float));
	cuda_check_error();
	compute_rpf_mass_GPU << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, pts_density, rpfs, rpf_cell_mass, rpf_cell_ave_mass);
	compute_mass_error << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, rpf_cell_mass, rpf_cell_ave_mass, mass_error);
	cuda_check_error();
}

void compute_restricted_power_face_mass_on_GPU_2(
	int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error)
{
	cudaMemset(mass_error, 0, sizeof(float));
	cuda_check_error();
	compute_rpf_mass_GPU_2 << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, pts_density, rpfs, rpf_cell_mass);
	compute_mass_error << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, rpf_cell_mass, rpf_cell_ave_mass, mass_error);
	cuda_check_error();
}

void compute_weight_on_GPU(int nbpts, float* pts_weights, float* pts_weights_2, AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error, float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch)
{
	compute_weight_GPU << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, pts_weights, rpf_cell_mass, rpf_cell_ave_mass, mass_error, pts, pts_pitch, pts_knn, pts_knn_pitch);
	compute_weight_2_GPU << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, pts_weights, pts_weights_2, pts_knn, pts_knn_pitch, rpfs, rpf_cell_mass, mass_error, pts, pts_pitch);
	cudaMemcpy(pts_weights, pts_weights_2, nbpts * sizeof(float), cudaMemcpyDeviceToDevice);
	cuda_check_error();
}

extern "C" void load_rpf_data_for_output_C(int nbpts, AllRestrictedPowerFaces* rpfs,
	float* rpf_vert, size_t rpfs_vert_pitch, int* rpf_vert_count) {
	load_rpf_data << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> > (nbpts,
		rpfs, rpf_vert, rpfs_vert_pitch, rpf_vert_count);
	cuda_check_error();
}

void print_rpf_to_obj_file(
	std::string filename, int nbrpf,
	std::vector<float> rpf_vert,
	std::vector<int> rpf_vert_count) {
	FILE *fp = fopen(filename.c_str(), "w");

	if (fp == NULL)
		return;

	int nbpts = rpf_vert.size() / 3;

	// Step 1. print vertices of all RPF
	FOR(i, nbrpf) { // i,[0, nbpts * F2F]
		int count = rpf_vert_count[i];
		if (count <= 0) {
			//printf("Empty rpf #%d", i);
			continue;
		}
			FOR(j, count) {
				float pt_x = rpf_vert[_MAX_RPF_ * i + j];
				float pt_y = rpf_vert[_MAX_RPF_ * i + nbpts + j];
				float pt_z = rpf_vert[_MAX_RPF_ * i + nbpts * 2 + j];
				/*if (pt_x < 0.0001 && pt_x > -0.0001) {
					printf("i %d count %d \n", i, rpf_vert_count[i]);
				}*/
				fprintf(fp, "v %f %f %f \n", pt_x, pt_y, pt_z);
			}
	}

	// Step 2. print facet of all rpf
	int sum_v = 1;
	FOR(i, nbrpf) {
		int count = rpf_vert_count[i];
		if (count <= 0)
			continue;

		fprintf(fp, "f ");
		FOR(j, count) {
			fprintf(fp, "%d ", sum_v);
			sum_v++;
		}
		fprintf(fp, "\n");
	}

}


extern "C" void update_pts_by_origin_mesh_points_C(int nbpts, int nbvert, int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch, int* facet, int* vertices_to_facets_dev, int* fsize,
	float* pts, size_t pts_pitch, float* pts_normal, size_t pts_normal_pitch, float* normal, size_t normal_pitch,
	float* pts_rpf_bary, size_t pts_rpf_bary_pitch,
	int* pts_rpf_bary_2_vert_knn, size_t pts_rpf_bary_2_vert_knn_pitch,
	float* pts_bary_dis_error) {

	update_pts_by_origin_mesh_points << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> > (nbpts, nbvert, nbidx,
		vert, vert_pitch, idx, idx_pitch, facet, vertices_to_facets_dev, fsize,
		pts, pts_pitch,  pts_normal, pts_normal_pitch, normal, normal_pitch,
		pts_rpf_bary, pts_rpf_bary_pitch,
		pts_rpf_bary_2_vert_knn, pts_rpf_bary_2_vert_knn_pitch, pts_bary_dis_error);
	cuda_check_error();
}

void compute_max_approximation_error(int nbpts, float* error) {

	int threads = 512;
	int shasize = sizeof(float) * threads;
	int blocks = (nbpts + threads - 1) / threads;
	do {
		max_approximation_error << <blocks, threads, shasize >> > (nbpts, error);
		nbpts = blocks;
		blocks = (nbpts + threads - 1) / threads;
	} while (nbpts > 1);
}

void estimation_point_cloud_normal_and_density(int nbpts, int nbpv, float* vert, size_t vert_pitch, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density, float* pts_density_2, int* pts_knn, size_t pts_knn_pitch,
	int* pts_knn_2, size_t pts_knn_2_pitch, float* normal, size_t normal_pitch, float* density)
{
	estimation_point_cloud_normal_and_density_on_gpu << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >  //  并行相关的块数
		(nbpts, nbpv, vert, vert_pitch, pts, pts_pitch, pts_normal, pts_normal_pitch, pts_density, pts_knn, pts_knn_pitch, pts_knn_2, pts_knn_2_pitch, normal, normal_pitch, density);
	compute_point_cloud_ave_density_GPU << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, pts_density, pts_density_2, pts_knn, pts_knn_pitch);
	cuda_check_error();
}

void compute_maxDensity_minDensity(std::vector<float> density_2 , int nbpts, float& min_density, float& max_density) {
	for (int i = 0; i < nbpts; i++) {
		min_density = density_2[i];
		if (density_2[i] < min_density) {
		}
		if (density_2[i] > max_density) {
			max_density = density_2[i];
		}
	}
}


__global__ void compute_empty_cell_gpu(int nbpts, AllRestrictedPowerFaces* rpfs, int* all_empty, int* has_empty, float* pts, size_t pts_pitch)
{
	int seed = blockIdx.x * blockDim.x + threadIdx.x;
	if (seed >= nbpts)
		return;
	int all_empty_flag = 1;
	for (int index = 0; index < rpfs[seed].length; index++) {
		if (rpfs[seed].rpf[index].nb_vert >= 3)
			all_empty_flag = 0;
		/*else {
			printf("empty_seed:%d, rpfs[seed].length: %d empty %d v % f % f % f \n", seed, rpfs[seed].length, rpfs[seed].rpf[index].nb_vert, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
		}*/
	}
	//if (seed == 2320) {
	//	printf("empty_seed:%d, rpfs[seed].length: %d empty %d v % f % f % f \n", seed, rpfs[seed].length, rpfs[seed].rpf[0].nb_vert, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
	//}
	
	if (all_empty_flag) {
		/*printf("all_empty_cell seed %d v %f %f %f\n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);*/
		//printf("empty_seed:%d, rpfs[seed].length: %d empty  v % f % f % f \n", seed, rpfs[seed].length, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch]);
		atomicAdd(all_empty, 1);
	}

	for (int index = 0; index < rpfs[seed].length; index++) {
		if (rpfs[seed].rpf[index].nb_vert < 3 && all_empty_flag == 0) //empty cell
		{
			//printf("has_empty_seed:%d, v %f %f %f ,%d, length: %d nb_vert %d \n", seed, pts[seed], pts[seed + pts_pitch], pts[seed + 2 * pts_pitch], index, rpfs[seed].length, rpfs[seed].rpf[index].nb_vert);
			atomicAdd(has_empty, 1);
			return;
		}
	}
}

void compute_empty_cell(int nbpts, AllRestrictedPowerFaces* rpfs, int* all_empty, int* has_empty, float* pts, size_t pts_pitch)
{
	cudaMemset(all_empty, 0, sizeof(int));
	cudaMemset(has_empty, 0, sizeof(int));

	cuda_check_error();
	compute_empty_cell_gpu << <nbpts / VORO_BLOCK_SIZE + 1, VORO_BLOCK_SIZE >> >
		(nbpts, rpfs, all_empty, has_empty, pts, pts_pitch);
}