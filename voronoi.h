#ifndef H_VORONOI_H
#define H_VORONOI_H

#include <iostream>
#include <vector>
#include <stdio.h>
#include <string>
#include <map>
#include <fstream>
#include <iomanip>
#include <ctime>
#include <math.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include "knncuda.h"
#include "params.h"
#include "voronoi_defs.h"

#define cuda_check(x) if (x!=cudaSuccess) exit(1);
#define max(a, b) ((a) > (b)) ? (a) : (b)
#define min(a, b) ((a) > (b)) ? (b) : (a)
#define FOR(I,UPPERBND) for(int I = 0; I<int(UPPERBND); ++I)

typedef unsigned char uchar;  // local indices with special values

__shared__ uchar3 tr_data[VORO_BLOCK_SIZE * _MAX_T_]; // memory pool for chained lists of triangles
__shared__ uchar boundary_next_data[VORO_BLOCK_SIZE * _MAX_P_];
__shared__ float4 clip_data[VORO_BLOCK_SIZE * _MAX_P_]; // clipping planes
__shared__ int neig_data[VORO_BLOCK_SIZE * _MAX_P_]; // neighbor site

__shared__ int2 rpf_neig_data[VORO_BLOCK_SIZE * _MAX_P_];
__shared__ float3 rpf_vert_data[VORO_BLOCK_SIZE * _MAX_P_];	// rpf vert


inline  __device__ uchar3& tr(int t) { return  tr_data[threadIdx.x*_MAX_T_ + t]; }
inline  __device__ uchar& boundary_next(int v) { return  boundary_next_data[threadIdx.x*_MAX_P_ + v]; }
inline  __device__ float4& clip(int v) { return  clip_data[threadIdx.x*_MAX_P_ + v]; }
inline  __device__ int& neig(int v) { return neig_data[threadIdx.x * _MAX_P_ + v]; }

inline __device__ int2& rpf_neig(int v) { return rpf_neig_data[threadIdx.x * _MAX_P_ + v]; }
inline __device__ float3& rpf_vert(int v) { return rpf_vert_data[threadIdx.x * _MAX_RPF_ + v]; }

static const uchar END_OF_LIST = 255;

struct RestrictedPowerFace {
	uchar nb_vert;							// number of vertices
	float3 rpf_vert[_MAX_P_];				// vertices of restricted power face
	float3 rpf_vert_connect[_MAX_P_];		// vertices of restricted power face for connection

	int2 rpf_neig[_MAX_P_];					// neigbor point ids

	bool rpf_vert_traversal[_MAX_P_];

	uchar rpf_id;							// current restricted power face point id
};

struct AllRestrictedPowerFaces {
	RestrictedPowerFace rpf[F2F];
	int length;
};

struct VoronoiCell {
	Status status;
	uchar nb_t, nb_v;
	uchar3 tr[_MAX_T_];
	float4 clip[_MAX_P_];

	int neig[_MAX_P_];

	float4 voro_seed;
	uchar voro_id;
	float dis;
	float density;
	float weight;
};

struct ConvexCell {
	__device__ ConvexCell(int p_seed, float* p_pts, size_t pitch, Status* p_status, float* p_weight = nullptr);
	__device__ ConvexCell(
		int p_seed, float* p_pts, size_t pitch, Status* p_status,
		int tid, float* vert, size_t vert_pitch,
		int* idx, size_t idx_pitch
	);
	__device__ ConvexCell(VoronoiCell& vc, Status* p_status);
	__device__ void clip_by_plane(int vid, int seed);
	__device__ void clip_by_plane(float4 eqn, int seed);
	__device__ float4 compute_triangle_point(uchar3 t, bool persp_divide = true) const;
	__device__ inline  uchar& ith_plane(uchar t, int i);
	__device__ int new_point(int vid);
	__device__ int new_point(float4 eqn);
	__device__ void new_triangle(uchar i, uchar j, uchar k);
	__device__ void compute_boundary(int seed ,bool f);
	__device__ bool is_security_radius_reached(float4 last_neig, float& dis);
	__device__ float4 point_from_index(int idx);
	__device__ float weight_from_index(int idx);

	__device__ bool triangle_is_in_conflict(uchar3 t, float4 eqn) const {
		return triangle_is_in_conflict_float(t, eqn);
	}

	__device__ bool triangle_is_in_conflict_float(uchar3 t, float4 eqn) const;
	__device__ bool triangle_is_in_conflict_double(uchar3 t, float4 eqn) const;

	__device__ bool triangle_is_on_surface(uchar3 t, float4 eqn) const;


	Status* status;
	uchar nb_t;
	uchar nb_r;
	float* pts = nullptr;
	size_t pts_pitch = 0;
	int voro_id;
	float4 voro_seed;
	uchar nb_v;
	uchar first_boundary_;
	uchar is_clip = 1; // ÅÐ¶ÏÊÇ·ñÇÐµ½ÁË
	float* weights = nullptr;
};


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
	int& nb_iter, bool print_flag);


__device__ void compute_octagon_boundingbox(float* x, float* y, float* z, int p_seed, float* p_pts, size_t pitch,
	float* normal, size_t normal_pitch, int* pts_knn, size_t pts_knn_pitch, float angle);

__global__ void compute_centroid_triangle_facet(int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch,
	float* facet_centroid, size_t facet_centroid_pitch);
extern "C" void compute_centroid_triangle_facet_C(int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch,
	float* facet_centroid, size_t facet_centroid_pitch);

__device__ void compute_ave_density(
	int seed, int nbpts,
	float* pts_density, float* pts_density_2,
	int* pts_knn, size_t pts_knn_pitch);
__global__ void compute_point_cloud_ave_density_GPU(
	int nbpts, float* pts_density, float* pts_density_2,
	int* pts_knn, size_t pts_knn_pitch);

__device__ int inverse(float *A, float *B, int length);
__device__ void compute_curvature_density(
	int seed, int nbpts, float* pts,
	size_t pts_pitch, float* pts_curvature,
	float* pts_density, int* pts_knn, size_t pts_knn_pitch);
__global__ void compute_point_cloud_curvature_density_GPU(
	int nbpts, float* pts,
	size_t pts_pitch, float* pts_curvature,
	float* pts_density, int* pts_knn, size_t pts_knn_pitch);
void compute_point_cloud_curvature_density_on_GPU(
	int nbpts, float* pts,
	size_t pts_pitch, float* pts_curvature,
	float* pts_density, float* pts_density_2, int* pts_knn, size_t pts_knn_pitch);

__device__ void compute_curvature_density_2(
	int seed, int nbpts, float* pts, size_t pts_pitch, 
	float* pts_normal, size_t pts_normal_pitch, float* pts_curvature,
	float* pts_density, int* pts_knn, size_t pts_knn_pitch);
__global__ void compute_point_cloud_curvature_density_GPU_2(
	int nbpts, float* pts,  size_t pts_pitch, 
	float* pts_normal, size_t pts_normal_pitch, float* pts_curvature,
	float* pts_density, int* pts_knn, size_t pts_knn_pitch);
void compute_point_cloud_curvature_density_on_GPU_2(
	int nbpts, float* pts, size_t pts_pitch, 
	float* pts_normal, size_t pts_normal_pitch, float* pts_curvature,
	float* pts_density, float* pts_density_2, int* pts_knn, size_t pts_knn_pitch);

__device__ void compute_curvature_density_3(
	int seed, int nbpts, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch, float* pts_curvature,
	float* pts_density, int* pts_knn, size_t pts_knn_pitch);
__global__ void compute_point_cloud_curvature_density_GPU_3(
	int nbpts, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch, float* pts_curvature,
	float* pts_density, int* pts_knn, size_t pts_knn_pitch);
void compute_point_cloud_curvature_density_on_GPU_3(
	int nbpts, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch, float* pts_curvature,
	float* pts_density, float* pts_density_2, int* pts_knn, size_t pts_knn_pitch);

__device__ void compute_voro_cell(
	float* pts, size_t pts_pitch, float* pts_weights,
	int* pts_knn, size_t pts_knn_pitch,
	float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density,
	int seed, VoronoiCell& vc, bool flag);
__global__ void voro_cell_test_GPU_param(
	int nbpts, float* pts, size_t pts_pitch, float* pts_weights, int* pts_knn, size_t pts_knn_pitch,
	float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density, VoronoiCell* voronoi_cells, bool flag);
extern "C" void voro_cell_test_GPU_param_C(
	int nbpts, float* pts, size_t pts_pitch, float* pts_weights,
	int* pts_knn, size_t pts_knn_pitch,
	float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density, VoronoiCell* voronoi_cells, bool flag);


__device__ void post_processing_for_rpf_GPU(int seed, float* facets_normal, size_t facets_normal_pitch, int pts_cur_facets_id, ConvexCell& cc, float4 facet_pt, RestrictedPowerFace& rpf);
__device__ void compute_barycenter_of_rpf_GPU(int seed,
	float* pts, size_t pts_pitch, RestrictedPowerFace* rpf, float* rpf_cell_bary, size_t rpf_cell_bary_pitch);
__global__ void compute_restricted_power_face_on_GPU(int nbpts, float* vert, size_t vert_pitch, 
	float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch, float* pts_weights, float* pts_density, bool flag, 
	float* pts_normal, size_t pts_normal_pitch,
	float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets, int* idx, size_t idx_pitch, int* facet, int* fsize, VoronoiCell* voronoi_cells,
	AllRestrictedPowerFaces* all_rpfs, AllRestrictedPowerFaces* all_rpf_copy, float* rpf_cell_bary, size_t rpf_cell_bary_pitch, int* is_concave, 
	float* facet_centroid, size_t facet_centroid_pitch, int nbfacets);
extern "C" void compute_restricted_power_face_on_GPU_C(int nbpts, float* vert, size_t vert_pitch,
	float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch, float* pts_weights, float* pts_density, bool flag,
	float* pts_normal, size_t pts_normal_pitch, float* facets_normal, size_t facets_normal_pitch, int* vertices_to_facets, int* idx, size_t idx_pitch, int* facet, int* fsize, VoronoiCell* voronoi_cells,
	AllRestrictedPowerFaces* all_rpfs, AllRestrictedPowerFaces * all_rpf_copy, float* rpf_cell_bary, size_t rpf_cell_bary_pitch, int* is_concave,
	float* facet_centroid, size_t facet_centroid_pitch, int nbfacets);

__device__ void compute_rpf_mass(
	int seed, int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass);
__device__ void compute_rpf_mass_2(
	int seed, int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass);
__global__ void compute_rpf_mass_GPU(
	int nbpts, float* pts_density,
	RestrictedPowerFace* rpf, float* rpf_cell_mass, float* rpf_cell_ave_mass);
__global__ void compute_rpf_mass_GPU_2(
	int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass);
__global__ void compute_mass_error(int nbpts, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error);
void compute_restricted_power_face_mass_on_GPU(
	int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error);
void compute_restricted_power_face_mass_on_GPU_2(
	int nbpts, float* pts_density,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error);

__device__ void compute_weight(int seed, int nbpts, float* pts_weights,
	float* rpf_cell_mass, float* rpf_cell_ave_mass, float*mass_error, 
	float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch);
__global__ void compute_weight_GPU(int nbpts, float* pts_weights,
	float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error, 
	float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch);
__global__ void compute_weight_2_GPU(int nbpts, float* pts_weight, float* pts_weight_2, int* pts_knn, size_t pts_knn_pitch, AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* mass_error, float* pts, size_t pts_pitch);

void compute_weight_on_GPU(int nbpts, float* pts_weights, float* pts_weights_2,
	AllRestrictedPowerFaces* rpfs, float* rpf_cell_mass, float* rpf_cell_ave_mass, float* mass_error,
	float* pts, size_t pts_pitch, int* pts_knn, size_t pts_knn_pitch);

__global__ void load_rpf_data(int nbpts, RestrictedPowerFace* rpf,
	float* rpf_vert_data, size_t rpf_vert_data_pitch, int* rpf_vert_count);
extern "C" void load_rpf_data_for_output_C(int nbpts, AllRestrictedPowerFaces * rpfs,
	float* rpf_vert, size_t rpfs_vert_pitch, int* rpf_vert_count);

void print_rpf_to_obj_file(
	std::string filename, int nbrpf,
	std::vector<float> rpf_vert,
	std::vector<int> rpf_vert_count);

__global__ void update_pts_by_origin_facet_points(int nbpts, int nbvert, int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch,
	float* facet_centroid, size_t facet_centroid_pitch,
	float* pts, size_t pts_pitch, float* pts_rpf_bary, size_t pts_rpf_bary_pitch,
	int* pts_rpf_bary_2_vert_knn, size_t pts_rpf_bary_2_vert_knn_pitch,
	float* pts_bary_dis_error);
extern "C" void update_pts_by_origin_facet_points_C(int nbpts, int nbvert, int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch,
	float* facet_centroid, size_t facet_centroid_pitch,
	float* pts, size_t pts_pitch, float* pts_rpf_bary, size_t pts_rpf_bary_pitch,
	int* pts_rpf_bary_2_vert_knn, size_t pts_rpf_bary_2_vert_knn_pitch,
	float* pts_bary_dis_error);

__device__ void nearest_projection_based_on_vertex(int seed, float* vert, size_t vert_pitch,
	int* idx, size_t idx_pitch, int* facet, int* vertices_to_facets_dev, int* fsize, float* pts, size_t pts_pitch,
	int knn_idx, float4 pt_rpf_bary, float4& project_facet_pt, float& project_facet_dis);
__global__ void update_pts_by_origin_mesh_points(int nbpts, int nbvert, int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch, int* facet, int* vertices_to_facets_dev, int* fsize, float* centors_of_facet, size_t centors_of_facets_pitch,
	float* pts, size_t pts_pitch,  float* pts_normal, size_t pts_normal_pitch, float* normal, size_t normal_pitch,
	float* pts_rpf_bary, size_t pts_rpf_bary_pitch,
	int* pts_rpf_bary_2_vert_knn, size_t pts_rpf_bary_2_vert_knn_pitch,
	float* pts_bary_dis_error);
extern "C" void update_pts_by_origin_mesh_points_C(int nbpts, int nbvert, int nbidx,
	float* vert, size_t vert_pitch, int* idx, size_t idx_pitch, int* facet, int* vertices_to_facets_dev, int* fsize,
	float* pts, size_t pts_pitch, float* pts_normal, size_t pts_normal_pitch, float* normal, size_t normal_pitch,
	float* pts_rpf_bary, size_t pts_rpf_bary_pitch,	int* pts_rpf_bary_2_vert_knn, size_t pts_rpf_bary_2_vert_knn_pitch,
	float* pts_bary_dis_error);

__global__ void max_approximation_error(int nbpts, float* error);
void compute_max_approximation_error(int nbpts, float* error);

__global__ void estimation_point_cloud_normal_and_density_on_gpu(int nbpts, int nbpv, float* vert, size_t vert_pitch, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density, 
	int* pts_knn, size_t pts_knn_pitch, int* pts_knn_2, size_t pts_knn_2_pitch, float* normal, size_t normal_pitch, float* density);
void estimation_point_cloud_normal_and_density(int nbpts, int nbpv, float* vert, size_t vert_pitch, float* pts, size_t pts_pitch,
	float* pts_normal, size_t pts_normal_pitch, float* pts_density, float* pts_density_2, 
	int* pts_knn, size_t pts_knn_pitch, int* pts_knn_2, size_t pts_knn_2_pitch, float* normal, size_t normal_pitch, float* density);

void compute_maxDensity_minDensity(std::vector<float> density_2, int nbpts, float& min_density, float& max_density);
//__global__ void compute_nclips(float nclipsK, float nclipsK_2, float* pts_density_2, int nbpts, int* nclips);
__global__ void compute_nclips(float nclipsK, float min_density, float* pts_density_2, int nbpts, int* nclips);

__global__ void compute_empty_cell_gpu(int nbpts, AllRestrictedPowerFaces* rpfs, int* all_empty, int* has_empty, float* pts, size_t pts_pitch);
void compute_empty_cell(int nbpts, AllRestrictedPowerFaces* rpfs, int* all_empty, int* has_empty, float* pts, size_t pts_pitch);
#endif // __VORONOI_H__