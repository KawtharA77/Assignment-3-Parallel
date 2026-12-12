// ============================================================
// ARTI 503 - Project Stage 3
// Final parallel K-Means++ (OpenMP)
//
// Based on the Assignment 2 code, which is based on the
// Stage 1 sequential code (same dataset and settings).
//
// What this program does:
//   1. Loads the dataset once (loading is NOT timed).
//   2. For each input size (first 1M, 5M and 10M points):
//        - runs the sequential version 3 times (baseline),
//        - runs the parallel version with 1, 2, 4 and 8
//          threads, 3 times each.
//   3. Checks every parallel run against the sequential result.
//   4. Calculates speed-up and efficiency.
//   5. Saves every run to stage3_results.csv and the averages,
//      speed-up and efficiency to stage3_summary.csv.
//
// Parallel parts:
//   - Assignment step: parallel for (no synchronisation needed,
//     each point writes only to its own assignments[i]).
//   - Update step: parallel for with REDUCTION (each thread
//     keeps private partial sums and counts, merged at the end).
//   - K-Means++ initialisation: sequential (each new centroid
//     depends on the previous ones), same seed in all versions.
//
// Compile (same command as Assignment 2):
//   g++ -fopenmp stage3_parallel.cpp -o stage3
// Run:
//   ./stage3            (or stage3.exe on Windows)
// ============================================================

#ifndef _OPENMP
#error "OpenMP is not enabled. GCC: add -fopenmp. Visual Studio: C/C++ > Language > OpenMP Support = Yes."
#endif

#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <random>
#include <limits>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <omp.h>


// ============================================================
// SETTINGS (same algorithm settings as Project Stage 1)
// ============================================================

std::string datasetFile = "10000000_3_10.csv";

const int K = 10;
const int MAX_ITERATIONS = 100;
const double TOLERANCE = 0.0001;
const unsigned int SEED = 42;

// Input sizes (first N points of the dataset), thread counts,
// and number of runs for each configuration
const int INPUT_SIZES[] = { 1000000, 5000000, 10000000 };
const int NUM_INPUT_SIZES = 3;
const int THREAD_COUNTS[] = { 1, 2, 4, 8 };
const int NUM_THREAD_COUNTS = 4;
const int NUM_RUNS = 3;

const std::string CSV_OUTPUT_FILE = "stage3_results.csv";
const std::string SUMMARY_CSV_FILE = "stage3_summary.csv";


// ============================================================
// TIMER (std::chrono::steady_clock, same as Stage 1)
// ============================================================

double nowSeconds() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}


// ============================================================
// POINT
// ============================================================

struct Point {
    double x;
    double y;
    double z;
};


// ============================================================
// RESULT OF ONE RUN
// ============================================================

struct RunResult {
    std::vector<Point> centroids;
    int iterations = 0;
    double time = 0.0;          // seconds
    long long lostCountUpdates = 0;   // should always be 0
};


// ============================================================
// LOAD DATASET (same as Stage 1)
// ============================================================

std::vector<Point> loadDataset(const std::string& filename) {

    std::vector<Point> data;
    std::ifstream file(filename);

    if (!file.is_open()) {
        std::cout << "Error: Could not open dataset: " << filename << "\n";
        return data;
    }

    std::string line;

    while (std::getline(file, line)) {

        if (line.empty()) {
            continue;
        }

        std::stringstream ss(line);
        Point point;
        char comma1, comma2;

        if (ss >> point.x >> comma1 >> point.y >> comma2 >> point.z) {
            data.push_back(point);
        }
    }

    return data;
}


// ============================================================
// SQUARED EUCLIDEAN DISTANCE (same as Stage 1)
// ============================================================

double squaredDistance(const Point& p1, const Point& p2) {

    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    double dz = p1.z - p2.z;

    return dx * dx + dy * dy + dz * dz;
}


// ============================================================
// SHARED HELPER: compute new centroids and their movement
// (runs sequentially in both versions)
// ============================================================

double computeNewCentroids(
    const std::vector<Point>& sums,
    const std::vector<int>& counts,
    std::vector<Point>& centroids
) {

    int numClusters = static_cast<int>(centroids.size());
    std::vector<Point> newCentroids = centroids;

    for (int k = 0; k < numClusters; ++k) {
        if (counts[k] > 0) {
            newCentroids[k].x = sums[k].x / counts[k];
            newCentroids[k].y = sums[k].y / counts[k];
            newCentroids[k].z = sums[k].z / counts[k];
        }
    }

    double maximumShift = 0.0;

    for (int k = 0; k < numClusters; ++k) {
        double shift = squaredDistance(centroids[k], newCentroids[k]);
        if (shift > maximumShift) {
            maximumShift = shift;
        }
    }

    centroids = newCentroids;
    return maximumShift;
}


// ############################################################
// PART A: SEQUENTIAL REFERENCE (same logic as Stage 1)
// ############################################################

std::vector<Point> initializeSequential(
    const std::vector<Point>& data,
    int numClusters,
    unsigned int seed
) {

    std::vector<Point> centroids;
    std::mt19937 generator(seed);

    std::uniform_int_distribution<size_t> randomIndex(0, data.size() - 1);
    centroids.push_back(data[randomIndex(generator)]);

    int n = static_cast<int>(data.size());
    std::vector<double> distances(n);

    while (static_cast<int>(centroids.size()) < numClusters) {

        double totalDistance = 0.0;

        for (int i = 0; i < n; ++i) {

            double minimumDistance = std::numeric_limits<double>::max();

            for (const Point& centroid : centroids) {
                double distance = squaredDistance(data[i], centroid);
                if (distance < minimumDistance) {
                    minimumDistance = distance;
                }
            }

            distances[i] = minimumDistance;
            totalDistance += minimumDistance;
        }

        if (totalDistance == 0.0) {
            break;
        }

        std::uniform_real_distribution<double> probability(0.0, totalDistance);
        double randomValue = probability(generator);
        double cumulativeDistance = 0.0;
        int chosenIndex = n - 1;

        for (int i = 0; i < n; ++i) {
            cumulativeDistance += distances[i];
            if (cumulativeDistance >= randomValue) {
                chosenIndex = i;
                break;
            }
        }

        centroids.push_back(data[chosenIndex]);
    }

    return centroids;
}


RunResult runSequential(const std::vector<Point>& data) {

    RunResult result;
    int n = static_cast<int>(data.size());

    double start = nowSeconds();

    result.centroids = initializeSequential(data, K, SEED);
    int numClusters = static_cast<int>(result.centroids.size());
    std::vector<int> assignments(n, -1);

    for (int iteration = 0; iteration < MAX_ITERATIONS; ++iteration) {

        // Assignment step
        for (int i = 0; i < n; ++i) {
            double minimumDistance = std::numeric_limits<double>::max();
            int nearestCluster = 0;
            for (int k = 0; k < numClusters; ++k) {
                double distance = squaredDistance(data[i], result.centroids[k]);
                if (distance < minimumDistance) {
                    minimumDistance = distance;
                    nearestCluster = k;
                }
            }
            assignments[i] = nearestCluster;
        }

        // Update step
        std::vector<Point> sums(numClusters, { 0.0, 0.0, 0.0 });
        std::vector<int> counts(numClusters, 0);

        for (int i = 0; i < n; ++i) {
            int cluster = assignments[i];
            sums[cluster].x += data[i].x;
            sums[cluster].y += data[i].y;
            sums[cluster].z += data[i].z;
            counts[cluster]++;
        }

        double maximumShift = computeNewCentroids(sums, counts, result.centroids);
        result.iterations = iteration + 1;

        if (maximumShift < TOLERANCE * TOLERANCE) {
            break;
        }
    }

    result.time = nowSeconds() - start;
    return result;
}



// ############################################################
// PART 3: PARALLEL IMPLEMENTATION (Member 3)
// ############################################################

// Assignment step: parallel and SAFE.
// Each point i writes only to assignments[i], so there is no race.
void assignmentStepParallel(
    const std::vector<Point>& data,
    const std::vector<Point>& centroids,
    std::vector<int>& assignments
) {

    int n = static_cast<int>(data.size());
    int numClusters = static_cast<int>(centroids.size());

    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {

        double minimumDistance = std::numeric_limits<double>::max();
        int nearestCluster = 0;

        for (int k = 0; k < numClusters; ++k) {
            double distance = squaredDistance(data[i], centroids[k]);
            if (distance < minimumDistance) {
                minimumDistance = distance;
                nearestCluster = k;
            }
        }

        assignments[i] = nearestCluster;
    }
}


// Update step: parallel and SAFE, using REDUCTION.
// Each thread adds its points into its own private copy of the
// sums and counts. OpenMP adds the private copies together at
// the end of the loop, so no update is lost and no lock is used.
double updateStepReduction(
    const std::vector<Point>& data,
    const std::vector<int>& assignments,
    std::vector<Point>& centroids,
    long long& lostCountUpdates
) {

    int n = static_cast<int>(data.size());
    int numClusters = static_cast<int>(centroids.size());

    std::vector<double> sumX(numClusters, 0.0);
    std::vector<double> sumY(numClusters, 0.0);
    std::vector<double> sumZ(numClusters, 0.0);
    std::vector<long long> count(numClusters, 0);

    double* sx = sumX.data();
    double* sy = sumY.data();
    double* sz = sumZ.data();
    long long* cnt = count.data();

    #pragma omp parallel for reduction(+ : sx[:numClusters], sy[:numClusters], sz[:numClusters], cnt[:numClusters])
    for (int i = 0; i < n; ++i) {
        int cluster = assignments[i];
        sx[cluster] += data[i].x;
        sy[cluster] += data[i].y;
        sz[cluster] += data[i].z;
        cnt[cluster]++;
    }

    std::vector<Point> sums(numClusters);
    std::vector<int> counts(numClusters);
    long long totalCounted = 0;

    for (int k = 0; k < numClusters; ++k) {
        sums[k] = { sumX[k], sumY[k], sumZ[k] };
        counts[k] = static_cast<int>(count[k]);
        totalCounted += count[k];
    }

    // Every point must be counted exactly once (expected: 0 lost)
    lostCountUpdates += static_cast<long long>(n) - totalCounted;

    return computeNewCentroids(sums, counts, centroids);
}


RunResult runParallel(const std::vector<Point>& data, int threads) {

    omp_set_num_threads(threads);

    RunResult result;
    int n = static_cast<int>(data.size());

    double start = nowSeconds();

    result.centroids = initializeSequential(data, K, SEED);
    std::vector<int> assignments(n, -1);

    for (int iteration = 0; iteration < MAX_ITERATIONS; ++iteration) {

        assignmentStepParallel(data, result.centroids, assignments);

        double maximumShift =
            updateStepReduction(data, assignments, result.centroids, result.lostCountUpdates);

        result.iterations = iteration + 1;

        if (maximumShift < TOLERANCE * TOLERANCE) {
            break;
        }
    }

    result.time = nowSeconds() - start;
    return result;
}


// ############################################################
// PART 4: CORRECTNESS CHECK AND PERFORMANCE METRICS (Member 4)
// ############################################################

// Largest coordinate difference between two sets of centroids
double maxCentroidDifference(const std::vector<Point>& a, const std::vector<Point>& b) {

    double maximumDifference = 0.0;

    for (size_t k = 0; k < a.size() && k < b.size(); ++k) {
        maximumDifference = std::max(maximumDifference, std::fabs(a[k].x - b[k].x));
        maximumDifference = std::max(maximumDifference, std::fabs(a[k].y - b[k].y));
        maximumDifference = std::max(maximumDifference, std::fabs(a[k].z - b[k].z));
    }

    return maximumDifference;
}

// A parallel run is correct if it needs the same number of
// iterations as the sequential run, loses no updates, and gives
// the same centroids (up to a tiny floating-point difference,
// because the parallel version adds the numbers in a different order).
bool isCorrect(const RunResult& reference, const RunResult& run) {

    if (run.iterations != reference.iterations) return false;
    if (run.lostCountUpdates != 0) return false;
    if (run.centroids.size() != reference.centroids.size()) return false;

    for (size_t k = 0; k < reference.centroids.size(); ++k) {
        const Point& r = reference.centroids[k];
        const Point& p = run.centroids[k];
        if (std::fabs(r.x - p.x) > 1e-6 * std::max(1.0, std::fabs(r.x))) return false;
        if (std::fabs(r.y - p.y) > 1e-6 * std::max(1.0, std::fabs(r.y))) return false;
        if (std::fabs(r.z - p.z) > 1e-6 * std::max(1.0, std::fabs(r.z))) return false;
    }

    return true;
}

// Speed-up   = sequential time / parallel time
// Efficiency = speed-up / number of threads
double speedUp(double sequentialTime, double parallelTime) {
    return sequentialTime / parallelTime;
}

double efficiency(double speedUpValue, int threads) {
    return speedUpValue / threads;
}

// Number of threads OpenMP really uses for a requested count
int actualThreads(int requested) {
    omp_set_num_threads(requested);
    int used = 0;
    #pragma omp parallel
    {
        #pragma omp single
        used = omp_get_num_threads();
    }
    return used;
}

// Machine and build information (for Section 3.6)
void printMachineInfo(std::ostream& out) {
    out << "Logical processors: " << omp_get_num_procs() << "\n";
#ifdef __VERSION__
    out << "Compiler: GCC " << __VERSION__ << "\n";
#endif
    out << "OpenMP version (_OPENMP): " << _OPENMP << "\n";
}


// ############################################################
// MAIN
// ############################################################

int main(int argc, char* argv[]) {

    if (argc > 1) {
        datasetFile = argv[1];
    }

    omp_set_dynamic(0);
    std::cout << std::fixed << std::setprecision(3);

    std::cout << "=====================================================\n";
    std::cout << " ARTI 503 - Project Stage 3\n";
    std::cout << " Final parallel K-Means++ (assignment: parallel for,\n";
    std::cout << " update: reduction)\n";
    std::cout << "=====================================================\n\n";

    printMachineInfo(std::cout);
    std::cout << "Loading dataset: " << datasetFile << " ...\n";

    std::vector<Point> fullData = loadDataset(datasetFile);

    if (fullData.empty()) {
        std::cout << "No data loaded.\n";
        return 1;
    }

    std::cout << "Points in file: " << fullData.size() << "\n";
    std::cout << "Clusters: " << K << " | Runs per configuration: " << NUM_RUNS << "\n\n";

    std::ofstream csv(CSV_OUTPUT_FILE);
    if (csv.is_open()) {
        csv << "points,version,threads,threads_used,run,iterations,time_s,"
               "lost_updates,max_centroid_difference,correct\n";
    }
    else {
        std::cout << "Warning: could not create " << CSV_OUTPUT_FILE
                  << " (results are still printed on screen).\n\n";
    }

    std::ostringstream summary;
    summary << std::fixed << std::setprecision(3);
    summary << "\n==================== SUMMARY ====================\n";
    summary << std::setw(10) << "Points" << std::setw(9) << "Threads"
            << std::setw(12) << "Avg time" << std::setw(10) << "Speed-up"
            << std::setw(12) << "Efficiency" << std::setw(10) << "Correct" << "\n";

    std::ostringstream summaryCsv;
    summaryCsv << std::fixed << std::setprecision(6);
    summaryCsv << "points,threads,threads_used,sequential_avg_s,parallel_avg_s,speedup,efficiency,correct_runs\n";

    for (int s = 0; s < NUM_INPUT_SIZES; ++s) {

        size_t size = std::min(static_cast<size_t>(INPUT_SIZES[s]), fullData.size());
        std::vector<Point> data(fullData.begin(), fullData.begin() + size);

        std::cout << "------------------------------------------------\n";
        std::cout << "Input size: " << size << " points\n";
        std::cout << "------------------------------------------------\n";

        // ---- Sequential baseline ----
        RunResult reference;
        double sequentialTotal = 0.0;

        for (int run = 1; run <= NUM_RUNS; ++run) {
            RunResult r = runSequential(data);
            if (run == 1) reference = r;
            sequentialTotal += r.time;

            std::cout << "Sequential | Run " << run << " | Iterations: " << r.iterations
                      << " | Time: " << r.time << " s\n";

            if (csv.is_open()) {
                csv << std::fixed << std::setprecision(6)
                    << size << ",sequential,1,1," << run << "," << r.iterations << ","
                    << r.time << ",0,0,YES\n";
            }
        }

        double sequentialAverage = sequentialTotal / NUM_RUNS;
        std::cout << "Sequential average: " << sequentialAverage << " s\n\n";

        summary << std::setw(10) << size << std::setw(9) << "seq"
                << std::setw(12) << sequentialAverage << std::setw(10) << "-"
                << std::setw(12) << "-" << std::setw(10) << "-" << "\n";

        // ---- Parallel runs ----
        for (int t = 0; t < NUM_THREAD_COUNTS; ++t) {

            int threads = THREAD_COUNTS[t];
            int used = actualThreads(threads);
            double parallelTotal = 0.0;
            int correctRuns = 0;

            for (int run = 1; run <= NUM_RUNS; ++run) {

                RunResult r = runParallel(data, threads);
                bool correct = isCorrect(reference, r);
                double difference = maxCentroidDifference(reference.centroids, r.centroids);

                parallelTotal += r.time;
                if (correct) correctRuns++;

                std::cout << "Threads: " << threads << " (used " << used << ")"
                          << " | Run " << run
                          << " | Iterations: " << r.iterations
                          << " | Time: " << r.time << " s"
                          << " | Lost updates: " << r.lostCountUpdates
                          << " | Max centroid diff: " << std::scientific << std::setprecision(2)
                          << difference << std::fixed << std::setprecision(3)
                          << " | Correct: " << (correct ? "YES" : "NO") << "\n";

                if (csv.is_open()) {
                    csv << std::fixed << std::setprecision(6)
                        << size << ",parallel," << threads << "," << used << "," << run << ","
                        << r.iterations << "," << r.time << "," << r.lostCountUpdates << ","
                        << std::scientific << difference << std::fixed << ","
                        << (correct ? "YES" : "NO") << "\n";
                }
            }

            double parallelAverage = parallelTotal / NUM_RUNS;
            double s_up = speedUp(sequentialAverage, parallelAverage);
            double eff = efficiency(s_up, threads);

            std::cout << "  -> Average: " << parallelAverage << " s | Speed-up: " << s_up
                      << " | Efficiency: " << eff << "\n\n";

            summary << std::setw(10) << size << std::setw(9) << threads
                    << std::setw(12) << parallelAverage << std::setw(10) << s_up
                    << std::setw(12) << eff
                    << std::setw(10) << (std::to_string(correctRuns) + "/" + std::to_string(NUM_RUNS)) << "\n";

            summaryCsv << size << "," << threads << "," << used << ","
                       << sequentialAverage << "," << parallelAverage << ","
                       << s_up << "," << eff << ","
                       << correctRuns << "/" << NUM_RUNS << "\n";
        }
    }

    std::cout << summary.str();
    std::cout << "\nSpeed-up = sequential average time / parallel average time\n";
    std::cout << "Efficiency = speed-up / number of threads\n";

    if (csv.is_open()) {
        std::cout << "\nAll runs saved to " << CSV_OUTPUT_FILE << "\n";
    }

    std::ofstream summaryFile(SUMMARY_CSV_FILE);
    if (summaryFile.is_open()) {
        summaryFile << summaryCsv.str();
        std::cout << "Summary saved to " << SUMMARY_CSV_FILE << "\n";
    }

    return 0;
}
