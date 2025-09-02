#pragma once

// system package
#include <stdio.h>
#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <iomanip>
#include <vector>
#include <math.h>
#include <map>

// project file
#include "line_stream.h"
#include "params.h"


struct Pair {
	int a, b;
	Pair(int _a, int _b) : a(_a), b(_b) {  }
};

struct Edge {
	int f1, f2;
	Edge() : f1(-1), f2(-1) {  }
	Edge(int _f1, int _f2) : f1(_f1), f2(_f2) {  }
	bool isBoundary();
	bool operator==(const Edge& e) const {
		return (f1 == e.f1 && f2 == e.f2) || (f1 == e.f2 && f2 == e.f1);
	}
};

struct EdgeItemCmp {
	bool operator()(const Pair& lhs, const Pair& rhs) const {
		if (lhs.a < rhs.a)
			return true;
		if (lhs.a > rhs.a)
			return false;
		return lhs.b < rhs.b;
	}

	bool operator()(const Edge& lhs, const Edge& rhs) const {
		if (lhs.f1 < rhs.f1)
			return true;
		if (lhs.f1 > rhs.f1)
			return false;
		return rhs.f2 < rhs.f2;
	}
};

struct AnglOfFacets {
	double angle;
	double dis;
	int index;
};


/*
 * Truncate the file path and get the model name
 *
 * @param[in]  filepath		mesh data file path
 * @param[out] model_name	model name of .obj format
 */
void substr_model_name(std::string filepath, std::string& model_name);

/*
 * Computing bounding box of a mesh model
 *
 * @param[in]  vertices		vertices of mesh model
 * @param[out] xmin			min x of bounding box
 * @param[out] ymin			min y of bounding box
 * @param[out] zmin			min z of bounding box
 * @param[out] xmax			max x of bounding box
 * @param[out] ymax			max y of bounding box
 * @param[out] zmax			max z of bounding box
 */
void get_bbox(const std::vector<float>& vertices,
	float& xmin, float& ymin, float& zmin,
	float& xmax, float& ymax, float& zmax);

void sampling_normalize(std::vector<float>& vertices, bool normalize = true);

/*
 * Loading mesh data (vertices, facets) from data file
 *
 * @param[in]  filename			mesh data file path (name)
 * @param[out] vertices			vertices of mesh
 * @param[out] facets			facets of mesh (saved by vertex ids)
 * @param[out] normalize		normalize the vertices to [0, 1000]
 */
bool load_mesh(const std::string& filename,
	std::vector<float>& vertices,
	std::vector<int>& indices,
	std::vector<std::vector<int>>& facets,
	bool normalize = false);


bool load_sampling_point(const std::string& filename,
	int& sampling_nb,
	std::vector<float>& pts,
	bool normalize = false);

/*
 * Transpose mesh vertices format
 *		[3 * i, 3 * i + 1, 3 * i + 2]  -->  [i, i + n, i + 2 * n]
 *
 * @param[out] pts			tranposed vertices
 * @param[in]  vert		origin vertices
 */
void pts_transpose(
	std::vector<float>& tranposed_pts,
	std::vector<int>& transposed_indices,
	std::vector<int>& transposed_pts_faces,
	std::vector<float>& vertices,
	std::vector<int>& indices,
	std::vector<std::vector<int>>& facets);

void export_resize_mesh_surface(
	const std::string& filename,
	const std::vector<float>& pts,
	const std::vector<int>& idx);

void feature_edge_extraction(
	const std::vector<float>&				origin_pts,
	const std::vector<int>&					origin_indices,
	const std::vector<std::vector<int>>&	origin_faces,
	std::vector<int>&						origin_feature);

void output_point_cloud_to_csv_file(
	const std::string filename,
	const std::vector<float>& pts);

void output_point_cloud_to_csv_file(
	const std::string filename,
	const std::vector<float>& pts,
	const std::vector<float>& barys,
	const std::vector<float>& updated_pts);

/*
 * Output point cloud data to .csv file
 *
 * @param[in] filename				output filename
 * @param[in] point_cloud			point cloud data (required)
 * @param[in] point_cloud_shadow	point cloud shadow data
 * @param[in] point_cloud_normal	point cloud normal data
 */
void output_point_cloud_and_shadow_normal_to_csv_file(
	const std::string filename,
	const std::vector<float> point_cloud,
	std::vector<float> point_cloud_shadow,
	std::vector<float> point_cloud_normal);

/*
 * Update data, use (Restricted Power Face) barycenter to reinitialize pts
 *
 * @param[out] pts				output filename
 * @param[in]  rpf_bary			barycenter of restricted power face
 */
void update_pts_by_rpf_bary(std::vector<float>& pts, std::vector<float>& rpf_bary);

/*
 * Output (optimized) final mesh data to .obj file
 *
 * @param[in] model_name		output filename, only model name required
 * @param[in] pts				mesh vertices data
 * @param[in] triangle_faces	mesh facets
 */
void output_final_result_to_OBJ_file(std::string mesh_filename,
	std::vector<float> pts, std::vector<int> triangle_faces);

/*
 * Compute triangle mesh quality. Here the mesh quality only used for initial mesh.
 * Note that: the vertices and indices are sorted by [3 * i, 3 * i + 1, 3 * i + 2]
 *
 * @param[in]  pts						mesh vertices data
 * @param[in]  indices					mesh facets
 * @param[out] Q_min					minimum Q of all triangles
 * @param[out] Q_max					maximum Q of all triangles
 * @param[out] Q_avg					average Q of all triangles
 * @param[out] theta_min				minimum theta of all triangles
 * @param[out] theta_max				maximum theta of all triangles
 * @param[out] theta_min_avg			average theta_min of all triangles
 * @param[out] theta_less_30_percent	percentage of number of triangles with less 30 theta
 * @param[out] theta_greater_90_percent	percentage of number of triangles with greater 90 theta
 */
void quality_of_mesh(const std::vector<float>& pts, const std::vector<int>& indices,
	float& Q_min, float& Q_max, float& Q_avg,
	float& theta_min, float& theta_max, float& theta_min_avg,
	float& theta_less_30_percent, float& theta_greater_90_percent);

/*
 * Compute triangle mesh quality. Here the mesh quality used for optimized mesh.
 * Note that: the vertices are sorted by [i, i + n, i + 2 * n]
 *			  the facets are sorted by [3 * i, 3 * i + 1, 3 * i + 2]
 *
 * @param[in]  pts						mesh vertices data
 * @param[in]  triangle_faces			mesh facets
 * @param[out] Q_min					minimum Q of all triangles
 * @param[out] Q_max					maximum Q of all triangles
 * @param[out] Q_avg					average Q of all triangles
 * @param[out] theta_min				minimum theta of all triangles
 * @param[out] theta_max				maximum theta of all triangles
 * @param[out] theta_min_avg			average theta_min of all triangles
 * @param[out] theta_less_30_percent	percentage of number of triangles with less 30 theta
 * @param[out] theta_greater_90_percent	percentage of number of triangles with greater 90 theta
 */
void quality_of_mesh(const std::vector<float>& pts,
	const std::vector<std::vector<int>>& triangle_faces,
	float& Q_min, float& Q_max, float& Q_avg,
	float& theta_min, float& theta_max, float& theta_min_avg,
	float& theta_less_30_percent, float& theta_greater_90_percent);