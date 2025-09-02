#include "utils.h"

template <class T>
struct vec3 {
	typedef vec3<T> thisclass;

	vec3() : x(0), y(0), z(0) { }
	vec3(T x_in, T y_in, T z_in) : x(x_in), y(y_in), z(z_in) {  }

	inline T length2() const { return x * x + y * y + z * z; }
	inline T length() const { return sqrt(x * x + y * y + z * z); }

	// operators
	inline thisclass& operator+=(const thisclass& v) { x += v.x; y += v.y; z += v.z; return *this; }
	inline thisclass& operator-=(const thisclass& v) { x -= v.x; y -= v.y; z -= v.z; return *this; }
	inline thisclass& operator*=(const thisclass& v) { x *= v.x; y *= v.y; z *= v.z; return *this; }
	inline thisclass& operator/=(const thisclass& v) { x /= v.x; y /= v.y; z /= v.z; return *this; }
	template <class T2>
	inline thisclass& operator*=(T2 s) { x *= T(s); y *= T(s); z *= T(s); return *this; }
	template <class T2>
	inline thisclass& operator/=(T2 s) { x /= T(s); y /= T(s); z /= T(s); return *this; }

	inline thisclass operator+ (const thisclass& v) const { return thisclass(x + v.x, y + v.y, z + v.z); }
	inline thisclass operator- (const thisclass& v) const { return thisclass(x - v.x, y - v.y, z - v.z); }
	template <class T2>
	inline thisclass operator* (T2 s) const { return thisclass(x*T(s), y*T(s), z*T(s)); }
	template <class T2>
	inline thisclass operator/ (T2 s) const { return thisclass(x / T(s), y / T(s), z / T(s)); }

	inline thisclass operator- () const { return thisclass(-x, -y, -z); }

	inline T& operator[](int idx) {
		switch (idx) {
		case 0: return x; break;
		case 1: return y; break;
		case 2: return z; break;
		}
		return x;
	}

	inline const T& operator[](int idx) const {
		switch (idx) {
		case 0: return x; break;
		case 1: return y; break;
		case 2: return z; break;
		}
		return x;
	}

	T x;
	T y;
	T z;
};

template<typename T>
inline void cross(vec3<T> A, vec3<T> B, vec3<T>& _cross) {
	_cross.x = A.y * B.z - A.z * B.y;
	_cross.y = A.z * B.x - A.x * B.z;
	_cross.z = A.x * B.y - A.y * B.x;
}

template<typename T>
inline void dot(vec3<T> A, vec3<T> B, T& _dot) {
	_dot = A.x * B.x + A.y * B.y + A.z * B.z;
}

// Triangle Mesh Quality, triangle area & half perimeter
template<typename T>
inline void compute_triangle_area_and_half_perimeter(vec3<T> u, vec3<T> v, vec3<T> w,
	T& hp, T& triangle_area) {

	float s1 = (u - v).length();
	float s2 = (u - w).length();
	float s3 = (v - w).length();
	hp = (s1 + s2 + s3) / 2;		// half perimeter
	triangle_area = sqrt(hp * (hp - s1) * (hp - s2) * (hp - s3));
}

// Triangle Mesh Quality, longest edge
template<typename T>
inline void compute_triangle_longest_side(vec3<T> u, vec3<T> v, vec3<T> w, float& longest_side) {

	float s1 = (u - v).length();
	float s2 = (u - w).length();
	float s3 = (v - w).length();
	longest_side = std::max(s1, std::max(s2, s3));
}

// Triangle Mesh Quality, Q
template<typename T>
inline void compute_triangle_Q(vec3<T> u, vec3<T> v, vec3<T> w, T& quality_Q) {

	float half_perimeter = 0, triangle_area = 0, longest_side = 0;
	compute_triangle_area_and_half_perimeter(u, v, w, half_perimeter, triangle_area);
	compute_triangle_longest_side(u, v, w, longest_side);
	quality_Q = (2 * sqrt(3) * triangle_area) / (half_perimeter * longest_side);
}

// Triangle Mesh Quality, theta min & theta max
inline void compute_triangle_theta_min_max(vec3<float> u, vec3<float> v, vec3<float> w,
	float& theta_min, float& theta_max) {

	vec3<float> v12(v.x - u.x, v.y - u.y, v.z - u.z);
	vec3<float> v13(w.x - u.x, w.y - u.y, w.z - u.z);
	vec3<float> v23(w.x - v.x, w.y - v.y, w.z - v.z);

	vec3<float> cross_v1, cross_v2, cross_v3;
	cross(v12, v13, cross_v1);
	cross(-v12, v23, cross_v2);
	cross(-v23, -v13, cross_v3);

	float dot_v1 = 0, dot_v2 = 0, dot_v3 = 0;
	dot(v12, v13, dot_v1);
	dot(-v12, v23, dot_v2);
	dot(-v23, -v13, dot_v3);

	float theta_1 = atan2(cross_v1.length(), dot_v1) * 180.0 / PI;
	float theta_2 = atan2(cross_v2.length(), dot_v2) * 180.0 / PI;
	float theta_3 = atan2(cross_v3.length(), dot_v3) * 180.0 / PI;

	theta_min = std::min(theta_1, std::min(theta_2, theta_3));
	theta_max = std::max(theta_1, std::max(theta_2, theta_3));

}

/*
 * Truncate the file path and get the model name
 *
 * @param[in]  filepath		mesh data file path
 * @param[out] model_name	model name of .obj format
 */
void substr_model_name(std::string filepath, std::string& model_name) {

	std::string ext = filepath.substr(filepath.find_last_of('/') + 1);
	model_name = ext.substr(0, ext.find_last_of('.'));
}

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
	float& xmax, float& ymax, float& zmax) {

	int nb_v = vertices.size() / 3;
	xmin = xmax = vertices[0];
	ymin = ymax = vertices[nb_v];
	zmin = zmax = vertices[2 * nb_v];
	for (int i = 1; i < nb_v; ++i)
	{
		xmin = (std::min)(xmin, vertices[i]);
		ymin = (std::min)(ymin, vertices[nb_v + i]);
		zmin = (std::min)(zmin, vertices[2 * nb_v + i]);
		xmax = (std::max)(xmax, vertices[i]);
		ymax = (std::max)(ymax, vertices[nb_v + i]);
		zmax = (std::max)(zmax, vertices[2 * nb_v + i]);
	}
	float d = xmax - xmin;
	d = (std::max)(d, ymax - ymin);
	d = (std::max)(d, zmax - zmin);
	d = 0.001f * d;
	xmin -= d;
	ymin -= d;
	zmin -= d;
	xmax += d;
	ymax += d;
	zmax += d;
}

void sampling_normalize(std::vector<float>& vertices, bool normalize) {

	float xmin, ymin, zmin, xmax, ymax, zmax;
	get_bbox(vertices, xmin, ymin, zmin, xmax, ymax, zmax);

	int nb_v = vertices.size() / 3;
	if (normalize) // normalize vertices between [0,1000]^3
	{
		float maxside = (std::max)((std::max)(xmax - xmin, ymax - ymin), zmax - zmin);	// okay
#pragma omp parallel for
		for (int i = 0; i < nb_v; ++i)
		{
			vertices[i] = 1000.f * (vertices[i] - xmin) / maxside;
			vertices[nb_v + i] = 1000.f * (vertices[nb_v + i] - ymin) / maxside;
			vertices[2 * nb_v + i] = 1000.f * (vertices[2 * nb_v + i] - zmin) / maxside;
		}
		get_bbox(vertices, xmin, ymin, zmin, xmax, ymax, zmax);
	}
}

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
	bool normalize) {

	std::cerr << "Mesh loading " << filename << std::endl;
	std::ifstream input(filename.c_str());
	if (!input) {
		std::cerr << "could not open file. " << std::endl;
		return false;
	}

	// Data Loading
	LineInputStream in(input);
	while (!in.eof()) {
		in.get_line();
		std::string keyword;
		in >> keyword;

		if (keyword == "v" || keyword == "V") {	// vertex
			float x, y, z;
			in >> x >> y >> z;
			vertices.push_back(x);
			vertices.push_back(y);
			vertices.push_back(z);

			// triangle facets
			facets.push_back(std::vector<int>());
		}
		else if (keyword == "f" || keyword == "F") { // triangle facet
			std::vector<int> cur_facet;

			while (!in.eol()) {
				std::string s;
				in >> s;
				if (s.length() > 0) {
					std::istringstream v_input(s);
					unsigned int index;
					v_input >> index;

					if (index < 1 || index > vertices.size() / 3) {
						std::cerr << "Out of bounds vertex index. " << std::endl;
					}
					else {
						cur_facet.push_back(index - 1);
					}

					char c;
					v_input >> c;
					if (c == '/')
						v_input >> index;
				}
			}

			if (cur_facet.size() < 3) {
				std::cerr << "Facet wit less than 3 vertices, ignoring. " << std::endl;
			}
			else {
				for (int i = 0; i < 3; i++) {
					indices.push_back(cur_facet[i]);
				}

				// current facet nb
				int nb_cur_facet = indices.size() / 3 - 1;
				facets[cur_facet[0]].push_back(nb_cur_facet);
				facets[cur_facet[1]].push_back(nb_cur_facet);
				facets[cur_facet[2]].push_back(nb_cur_facet);
			}
		}
	} // All vertices and facets have been loaded
	input.close();

	sampling_normalize(vertices, normalize);

	return true;
}

bool load_sampling_point(const std::string& filename,
	int& sampling_nb,
	std::vector<float>& pts,
	bool normalize) {

	std::cerr << "Sampling point loading " << filename << std::endl;
	std::ifstream input(filename.c_str());
	if (!input) {
		std::cerr << "could not open file. " << std::endl;
		return false;
	}

	std::vector<vec3<float>> tmpts;
	LineInputStream in(input);
	while (!in.eof()) {
		in.get_line();
		float x, y, z;
		in >> x >> y >> z;
		vec3<float> tm(x, y, z);
		tmpts.push_back(tm);
	}
	input.close();

	pts.clear();
	sampling_nb = tmpts.size();
	pts.resize(3 * sampling_nb, 0);
	for (int i = 0; i < sampling_nb; i++) {
		pts[i] = tmpts[i].x;
		pts[i + sampling_nb] = tmpts[i].y;
		pts[i + 2 * sampling_nb] = tmpts[i].z;
	}

	sampling_normalize(pts, normalize);

	return true;
}

/*
 * Transpose mesh vertices format
 *		[3 * i, 3 * i + 1, 3 * i + 2]  -->  [i, i + n, i + 2 * n]
 *
 * @param[out] pts			tranposed vertices
 * @param[in]  vert			origin vertices
 */
void pts_transpose(
	std::vector<float>& tranposed_pts,
	std::vector<int>& transposed_indices,
	std::vector<int>& transposed_pts_faces,
	std::vector<float>& vertices,
	std::vector<int>& indices,
	std::vector<std::vector<int>>& facets) {

	// points transpose
	int nbpts = vertices.size() / 3;
	tranposed_pts.resize(3 * nbpts);
	for (int i = 0; i < nbpts; i++) {
		tranposed_pts[i] = vertices[3 * i];
		tranposed_pts[i + nbpts] = vertices[3 * i + 1];
		tranposed_pts[i + nbpts * 2] = vertices[3 * i + 2];
	}

	// facets tranpose
	int nbidx = indices.size() / 3;
	transposed_indices.resize(3 * nbidx);
	for (int i = 0; i < nbidx; i++) {
		transposed_indices[i] = indices[3 * i];
		transposed_indices[i + nbidx] = indices[3 * i + 1];
		transposed_indices[i + 2 * nbidx] = indices[3 * i + 2];
	}

	// point facet transpose
	transposed_pts_faces.resize(nbpts * _ORIGIN_FACE_, -1);
	for (int i = 0; i < nbpts; i++) {
		int count_faces = facets[i].size();
		for (int j = 0; j < count_faces; j++) {
			transposed_pts_faces[i * _ORIGIN_FACE_ + j] = facets[i][j];
		}
	}
}

void export_resize_mesh_surface(
	const std::string& filename,
	const std::vector<float>& pts,
	const std::vector<int>& idx) {

	FILE *fp = fopen(filename.c_str(), "w");
	if (fp == NULL)
		return;

	int nbpts = pts.size() / 3;
	int nbidx = idx.size() / 3;
	std::cerr << "nbpts = " << nbpts << ", nbidx = " << nbidx << std::endl;

	// output pts, [i, i + nbpts, i + 2 * nbpts]
	fprintf(fp, "\% vertices %d  faces %d \n\n", nbpts, nbidx);
	for (int i = 0; i < nbpts; i++) {
		fprintf(fp, "v %f %f %f \n", pts[i], pts[i + nbpts], pts[i + 2 * nbpts]);
	}

	// output idx, [i, i + nbidx, i + 2 * nbidx]
	//fprintf(fp, "\% faces %d \n\n", nbidx);
	for (int j = 0; j < nbidx; j++) {
		fprintf(fp, "f %d %d %d \n", idx[j] + 1, idx[j + nbidx] + 1, idx[j + 2 * nbidx] + 1);
	}

	fclose(fp);
}

inline void sort_face_vertices_ids(int& a, int& b, int& c, const int i) {
	if (i == a)
		return;
	if (i == b)
		std::swap(a, b);
	if (i == c)
		std::swap(a, c);
}

void feature_edge_extraction(
	const std::vector<float>&				origin_pts,
	const std::vector<int>&				origin_indices,
	const std::vector<std::vector<int>>&	origin_faces,
	std::vector<int>&						origin_feature) {

	int nbpts = origin_pts.size() / 3;
	int nbidx = origin_indices.size() / 3;
	origin_feature.resize(nbpts, -1);

	// create edges map
	std::map<Pair, Edge, EdgeItemCmp> edgeMap;

	// traversal vertices, load edge info
	std::vector<bool> traversal_flag(nbpts, false);
	for (int i = 0; i < nbpts; i++) {
		traversal_flag[i] = true;
		int face_count = origin_faces[i].size();

		// all faces
		for (int j = 0; j < face_count; j++) {
			// current face id
			int cur_face_id = origin_faces[i][j];

			// current face vertices ids
			int id1 = origin_indices[cur_face_id];
			int id2 = origin_indices[cur_face_id + nbidx];
			int id3 = origin_indices[cur_face_id + 2 * nbidx];
			sort_face_vertices_ids(id1, id2, id3, i);

			// create edge
			std::vector<Pair> pairs;
			if (!traversal_flag[id2])
				pairs.push_back(Pair(id1, id2));
			if (!traversal_flag[id3])
				pairs.push_back(Pair(id1, id3));

			// edge-face relation
			for (int k = 0; k < pairs.size(); k++) {
				auto iter = edgeMap.find(pairs[k]);
				if (iter != edgeMap.end()) {
					iter->second.f2 = cur_face_id;
				}
				else {
					edgeMap[pairs[k]] = Edge(cur_face_id, -1);
				}
			}
		}
	}

	// traversal edge, extract sharp features
	std::map<Pair, Edge, EdgeItemCmp>::iterator iter;
	for (iter = edgeMap.begin(); iter != edgeMap.end(); iter++) {
		// current edge
		Edge edge = iter->second;
		// current adjacent faces ids
		int edge_face_1 = edge.f1;
		int edge_face_2 = edge.f2;

		// current edge two vertices 
		Pair vert_pair = iter->first;
		if (origin_feature[vert_pair.a] == 1 && origin_feature[vert_pair.b] == 1)
			continue;

		// face 1
		int face_1_id1 = origin_indices[edge_face_1];
		int face_1_id2 = origin_indices[edge_face_1 + nbidx];
		int face_1_id3 = origin_indices[edge_face_1 + 2 * nbidx];
		vec3<float> face_1_v1(origin_pts[face_1_id1], origin_pts[face_1_id1 + nbpts], origin_pts[face_1_id1 + 2 * nbpts]);
		vec3<float> face_1_v2(origin_pts[face_1_id2], origin_pts[face_1_id2 + nbpts], origin_pts[face_1_id2 + 2 * nbpts]);
		vec3<float> face_1_v3(origin_pts[face_1_id3], origin_pts[face_1_id3 + nbpts], origin_pts[face_1_id3 + 2 * nbpts]);
		vec3<float> face_1_u = face_1_v2 - face_1_v1;
		vec3<float> face_1_v = face_1_v3 - face_1_v1;
		vec3<float> face_1_norm;
		cross(face_1_u, face_1_v, face_1_norm);

		// face 2
		int face_2_id1 = origin_indices[edge_face_2];
		int face_2_id2 = origin_indices[edge_face_2 + nbidx];
		int face_2_id3 = origin_indices[edge_face_2 + 2 * nbidx];
		vec3<float> face_2_v1(origin_pts[face_2_id1], origin_pts[face_2_id1 + nbpts], origin_pts[face_2_id1 + 2 * nbpts]);
		vec3<float> face_2_v2(origin_pts[face_2_id2], origin_pts[face_2_id2 + nbpts], origin_pts[face_2_id2 + 2 * nbpts]);
		vec3<float> face_2_v3(origin_pts[face_2_id3], origin_pts[face_2_id3 + nbpts], origin_pts[face_2_id3 + 2 * nbpts]);
		vec3<float> face_2_u = face_2_v2 - face_2_v1;
		vec3<float> face_2_v = face_2_v3 - face_2_v1;
		vec3<float> face_2_norm;
		cross(face_2_u, face_2_v, face_2_norm);

		// face normal theta
		vec3<float> cross_n;
		float dot_n;
		cross(face_1_norm, face_2_norm, cross_n);
		dot(face_1_norm, face_2_norm, dot_n);
		float theta = atan2(cross_n.length(), dot_n) * 180.0 / PI;
		if (theta > _MAX_FEATURE_THETA_) {  // feature edge
			origin_feature[vert_pair.a] = 1;
			origin_feature[vert_pair.b] = 1;
		}
	}
}

void output_point_cloud_to_csv_file(
	const std::string filename,
	const std::vector<float>& pts) {

	int nbpts = pts.size() / 3;

	std::ofstream record(filename, std::ios::app);
	record << "nb, pts_x, pts_y, pts_z \n";
	record << std::setprecision(5) << std::setiosflags(std::ios::fixed);
	for (int i = 0; i < nbpts; i++) {
		record << i << ", "
			<< pts[i] << ", " << pts[i + nbpts] << ", " << pts[i + nbpts * 2] << " \n";
	}
}

void output_point_cloud_to_csv_file(
	const std::string filename,
	const std::vector<float>& pts,
	const std::vector<float>& barys,
	const std::vector<float>& updated_pts) {

	int nbpts = pts.size() / 3;

	std::ofstream record(filename, std::ios::app);
	record << "nb, pts_x, pts_y, pts_z, barys_x, barys_y, barys_z, up_x, up_y, up_z, Dev_pts_up \n";
	record << std::setprecision(5) << std::setiosflags(std::ios::fixed);
	for (int i = 0; i < nbpts; i++) {
		record << i << ", "
			<< pts[i] << ", " << pts[i + nbpts] << ", " << pts[i + nbpts * 2] << ", "
			<< barys[i] << ", " << barys[i + nbpts] << ", " << barys[i + 2 * nbpts] << ", "
			<< updated_pts[i] << ", " << updated_pts[i + nbpts] << ", " << updated_pts[i + 2 * nbpts] << ", "
			<< sqrt((pts[i] - updated_pts[i]) * (pts[i] - updated_pts[i]) + (pts[i + nbpts] - updated_pts[i + nbpts]) * (pts[i + nbpts] - updated_pts[i + nbpts]) + (pts[i + 2 * nbpts] - updated_pts[i + 2 * nbpts]) * (pts[i + 2 * nbpts] - updated_pts[i + 2 * nbpts])) << ", "
			<< " \n";
	}
}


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
	std::vector<float> point_cloud_normal) {

	int nbpts = point_cloud.size() / 3;

	if (point_cloud_shadow.empty())
		point_cloud_shadow.resize(3 * nbpts, 0);
	if (point_cloud_normal.empty())
		point_cloud_normal.resize(3 * nbpts, 0);

	std::cerr << nbpts << std::endl;

	std::ofstream record(filename, std::ios::app);
	record << "nb, pts_x, pts_y, pts_z, shadow_x, shadow_y, shadow_z, norm_x, norm_y, norm_z \n";
	record << std::setprecision(5) << std::setiosflags(std::ios::fixed);
	for (int i = 0; i < nbpts; i++) {
		record << i << ", "
			<< point_cloud[i] << ", " << point_cloud[i + nbpts] << ", " << point_cloud[i + nbpts * 2] << ", "
			<< point_cloud_shadow[i] << ", " << point_cloud_shadow[i + nbpts] << ", " << point_cloud_shadow[i + nbpts * 2] << ", "
			<< point_cloud_normal[i] << ", " << point_cloud_normal[i + nbpts] << ", " << point_cloud_normal[i + nbpts * 2] << "\n";
	}
}

/*
 * Update data, use (Restricted Power Face) barycenter to reinitialize pts
 *
 * @param[out] pts				output filename
 * @param[in]  rpf_bary			barycenter of restricted power face
 */
void update_pts_by_rpf_bary(std::vector<float>& pts, std::vector<float>& rpf_bary) {

	int nbpts = pts.size() / 3;
	pts.clear();
	pts.resize(nbpts * 3);

	for (int i = 0; i < nbpts; i++) {
		pts[i] = rpf_bary[i];
		pts[i + nbpts] = rpf_bary[i + nbpts];
		pts[i + nbpts * 2] = rpf_bary[i + nbpts * 2];
	}
}

/*
 * Output (optimized) final mesh data to .obj file
 *
 * @param[in] mesh_filename		output filename
 * @param[in] pts				mesh vertices data
 * @param[in] triangle_faces	mesh facets
 */
void output_final_result_to_OBJ_file(std::string mesh_filename,
	std::vector<float> pts, std::vector<int> triangle_faces) {

	FILE *fp = fopen(mesh_filename.c_str(), "w");
	if (fp == NULL)
		return;

	int nbpts = pts.size() / 3;
	int nb_face = triangle_faces.size() / 3;
	// output pts (Attention: pts is sorted as [i, i + nbpts, i + 2 * nbpts])
	fprintf(fp, "\% vertices %d \n\n", nbpts);
	for (int i = 0; i < nbpts; i++) {
		float _x = pts[i];
		float _y = pts[i + nbpts];
		float _z = pts[i + 2 * nbpts];
		fprintf(fp, "v %f %f %f \n", _x, _y, _z);
	}

	// output faces (Attention: faces is sorted as [3 * i, 3 * i + 1, 3 * i + 2])
	for (int j = 0; j < nb_face; j++) {
		int face_id_first = triangle_faces[3 * j];
		int face_id_second = triangle_faces[3 * j + 1];
		int face_id_third = triangle_faces[3 * j + 2];
		fprintf(fp, "f %d %d %d \n", face_id_first, face_id_second, face_id_third);
	}

	fclose(fp);
}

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
	float& theta_less_30_percent, float& theta_greater_90_percent) {

	int nbpts = pts.size() / 3;
	int nbfaces = indices.size() / 3;

	// Quality measurements
	Q_min = FLT_MAX, Q_max = FLT_MIN, Q_avg = 0;
	theta_min = FLT_MAX, theta_max = FLT_MIN, theta_min_avg = 0;
	theta_less_30_percent = 0, theta_greater_90_percent = 0;
	int cnt_theta_less_30 = 0, cnt_theta_greater_90 = 0;

	for (int i = 0; i < nbfaces; i++) {
		// triangle vertices
		int face_id_1 = indices[i];
		int face_id_2 = indices[i + nbfaces];
		int face_id_3 = indices[i + 2 * nbfaces];
		vec3<float> vert_1(pts[face_id_1], pts[face_id_1 + nbpts], pts[face_id_1 + 2 * nbpts]);
		vec3<float> vert_2(pts[face_id_2], pts[face_id_2 + nbpts], pts[face_id_2 + 2 * nbpts]);
		vec3<float> vert_3(pts[face_id_3], pts[face_id_3 + nbpts], pts[face_id_3 + 2 * nbpts]);

		// Triangle quality
		float Q = 0;
		compute_triangle_Q(vert_1, vert_2, vert_3, Q);
		Q_avg += Q;
		Q_min = (Q_min > Q) ? Q : Q_min;
		Q_max = (Q_max < Q) ? Q : Q_max;

		// Triangle theta
		float theta_cur_min = 0, theta_cur_max = 0;
		compute_triangle_theta_min_max(vert_1, vert_2, vert_3, theta_cur_min, theta_cur_max);
		theta_min_avg += theta_cur_min;
		theta_min = (theta_min > theta_cur_min) ? theta_cur_min : theta_min;
		theta_max = (theta_max < theta_cur_max) ? theta_cur_max : theta_max;
		if (theta_cur_min < 30)
			cnt_theta_less_30++;
		if (theta_cur_max > 90)
			cnt_theta_greater_90++;
	}

	Q_avg /= nbfaces;
	theta_min_avg /= nbfaces;
	theta_less_30_percent = (double)cnt_theta_less_30 / nbfaces;
	theta_greater_90_percent = (double)cnt_theta_greater_90 / nbfaces;

	// Output to console
	/*std::cerr << std::endl;
	std::cerr << "===============================================================" << std::endl;
	std::cerr << "                    Traingle Mesh Quality                      " << std::endl;
	std::cerr << "Quality #1: "													   << std::endl;
	std::cerr << "  Quality:  Q_min = " << Q_min								   << std::endl;
	std::cerr << "  Quality:  Q_max = " << Q_max								   << std::endl;
	std::cerr << "  Quality:  Q_avg = " << Q_avg								   << std::endl;
	std::cerr << "Quality #2: "													   << std::endl;
	std::cerr << "  Quality:  Theta_min = " << theta_min						   << std::endl;
	std::cerr << "  Quality:  Theta_max = " << theta_max						   << std::endl;
	std::cerr << "  Quality:  Theta_min_avg = " << theta_min_avg				   << std::endl;
	std::cerr << "  Quality:  Percentage ( <30 ) = " << theta_less_30_percent      << std::endl;
	std::cerr << "  Quality:  Percentage ( >90 ) = " << theta_greater_90_percent   << std::endl;
	std::cerr << "===============================================================" << std::endl;
	std::cerr << std::endl << std::endl;*/
}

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
	float& theta_less_30_percent, float& theta_greater_90_percent) {

	int nbpts = pts.size() / 3;
	int nbfaces = 0;

	// Quality measurement
	Q_min = FLT_MAX, Q_max = FLT_MIN, Q_avg = 0;
	theta_min = FLT_MAX, theta_max = FLT_MIN, theta_min_avg = 0;
	int cnt_theta_less_30 = 0, cnt_theta_greater_90 = 0;

	for (int i = 0; i < nbpts; i++) {
		int nb_face = triangle_faces[i].size() / 3;
		nbfaces += nb_face;
		for (int j = 0; j < nb_face; j++) {
			// Triangle vertices
			int face_id_first = triangle_faces[i][3 * j] - 1;
			int face_id_second = triangle_faces[i][3 * j + 1] - 1;
			int face_id_third = triangle_faces[i][3 * j + 2] - 1;
			vec3<float> vert_1(pts[face_id_first], pts[face_id_first + nbpts], pts[face_id_first + 2 * nbpts]);
			vec3<float> vert_2(pts[face_id_second], pts[face_id_second + nbpts], pts[face_id_second + 2 * nbpts]);
			vec3<float> vert_3(pts[face_id_third], pts[face_id_third + nbpts], pts[face_id_third + 2 * nbpts]);

			// Triangle quality
			float Q = 0;
			compute_triangle_Q(vert_1, vert_2, vert_3, Q);
			Q_avg += Q;
			Q_min = (Q_min > Q) ? Q : Q_min;
			Q_max = (Q_max < Q) ? Q : Q_max;

			// Triangle theta
			float theta_cur_min = 0, theta_cur_max = 0;
			compute_triangle_theta_min_max(vert_1, vert_2, vert_3, theta_cur_min, theta_cur_max);
			theta_min_avg += theta_cur_min;
			theta_min = (theta_min > theta_cur_min) ? theta_cur_min : theta_min;
			theta_max = (theta_max < theta_cur_max) ? theta_cur_max : theta_max;
			if (theta_cur_min < 30)
				cnt_theta_less_30++;
			if (theta_cur_max > 90)
				cnt_theta_greater_90++;

			/*std::cerr << "[" << vert_1.x << ", " << vert_1.y << ", " << vert_1.z << "], "
				<< "[" << vert_2.x << ", " << vert_2.y << ", " << vert_2.z << "], "
				<< "[" << vert_3.x << ", " << vert_3.y << ", " << vert_3.z << "], "
				<< "Q = " << Q << ", theta_cur_min = " << theta_cur_min << ", theta_cur_max = " << theta_cur_max << std::endl;*/
		}
	}

	Q_avg /= nbfaces;
	theta_min_avg /= nbfaces;
	theta_less_30_percent = (double)cnt_theta_less_30 / nbfaces;
	theta_greater_90_percent = (double)cnt_theta_greater_90 / nbfaces;

	// Output to console
	/*std::cerr << std::endl;
	std::cerr << "===============================================================" << std::endl;
	std::cerr << "                    Traingle Mesh Quality                      " << std::endl;
	std::cerr << "Quality #1: " << std::endl;
	std::cerr << "  Quality:  Q_min = " << Q_min << std::endl;
	std::cerr << "  Quality:  Q_max = " << Q_max << std::endl;
	std::cerr << "  Quality:  Q_avg = " << Q_avg << std::endl;
	std::cerr << "Quality #2: " << std::endl;
	std::cerr << "  Quality:  Theta_min = " << theta_min << std::endl;
	std::cerr << "  Quality:  Theta_max = " << theta_max << std::endl;
	std::cerr << "  Quality:  Theta_min_avg = " << theta_min_avg << std::endl;
	std::cerr << "  Quality:  Percentage ( <30 ) = " << theta_less_30_percent << std::endl;
	std::cerr << "  Quality:  Percentage ( >90 ) = " << theta_greater_90_percent << std::endl;
	std::cerr << "===============================================================" << std::endl;
	std::cerr << std::endl << std::endl;*/
}