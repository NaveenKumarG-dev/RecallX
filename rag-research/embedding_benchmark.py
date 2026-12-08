import time
import torch

from itertools import islice
from statistics import mean

from common.data_loader import load_documents
from common.embedder import Embedder


# Configuration

INPUT_PATH = "datasets/nq/chunks_10k_offsets.jsonl"

NUM_CHUNKS = 2048

BATCH_SIZES = [1, 4, 8, 16, 24, 32, 64, 128]

NUM_TRIALS = 3


# Calculate token lengths using embedding tokenizer

def calculate_lengths(chunks, tokenizer):

    texts = [chunk["text"] for chunk in chunks]

    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=512,
        return_length=True
    )

    return encoded["length"]


# Sort complete chunk records by token length

def sort_chunks_by_length(chunks, tokenizer):

    lengths = calculate_lengths(chunks, tokenizer)

    sorted_chunks = sorted(
        zip(lengths, chunks),
        key=lambda item: item[0]
    )

    return [
        chunk
        for length, chunk in sorted_chunks
    ]


# Benchmark embedding generation

def benchmark(embedder, chunks, batch_size):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    is_cuda = embedder.device.type == "cuda"

    # GPU warm-up
    embedder.embed_documents(texts[:batch_size])

    if is_cuda:

        torch.cuda.synchronize(embedder.device)

        torch.cuda.reset_peak_memory_stats(
            embedder.device
        )

    start_time = time.perf_counter()

    total_embeddings = 0

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        embeddings = embedder.embed_documents(batch)

        total_embeddings += embeddings.shape[0]

    if is_cuda:

        torch.cuda.synchronize(embedder.device)

    elapsed_time = time.perf_counter() - start_time

    throughput = total_embeddings / elapsed_time

    peak_memory = None

    if is_cuda:

        peak_memory = (
            torch.cuda.max_memory_allocated(
                embedder.device
            ) / (1024 ** 2)
        )

    return {
        "batch_size": batch_size,
        "total_embeddings": total_embeddings,
        "elapsed_time": elapsed_time,
        "throughput": throughput,
        "peak_memory": peak_memory
    }


# Print individual trial results

def print_trial(result, trial):

    print(f"\nTrial: {trial}")

    print(
        f"Batch Size: {result['batch_size']}"
    )

    print(
        f"Total Embeddings: "
        f"{result['total_embeddings']}"
    )

    print(
        f"Time: "
        f"{result['elapsed_time']:.4f} seconds"
    )

    print(
        f"Throughput: "
        f"{result['throughput']:.2f} chunks/sec"
    )

    if result["peak_memory"] is not None:

        print(
            f"Peak GPU Memory: "
            f"{result['peak_memory']:.2f} MiB"
        )


# Run all trials for a batching strategy

def benchmark_strategy(
    embedder,
    chunks,
    strategy_name
):

    results = []

    print("\n" + "=" * 60)
    print(f"Strategy: {strategy_name}")
    print("=" * 60)

    for batch_size in BATCH_SIZES:

        trials = []

        for trial in range(1, NUM_TRIALS + 1):

            result = benchmark(
                embedder,
                chunks,
                batch_size
            )

            trials.append(result)

            print_trial(result, trial)

        avg_time = mean(
            result["elapsed_time"]
            for result in trials
        )

        avg_throughput = mean(
            result["throughput"]
            for result in trials
        )

        memory_values = [
            result["peak_memory"]
            for result in trials
            if result["peak_memory"] is not None
        ]

        peak_memory = (
            max(memory_values)
            if memory_values
            else None
        )

        results.append({
            "strategy": strategy_name,
            "batch_size": batch_size,
            "avg_time": avg_time,
            "avg_throughput": avg_throughput,
            "peak_memory": peak_memory
        })

    return results


# Print final comparison table

def print_summary(results):

    print("\n" + "=" * 85)
    print("BENCHMARK SUMMARY")
    print("=" * 85)

    print(
        f"{'Strategy':<16}"
        f"{'Batch Size':>12}"
        f"{'Avg Time (s)':>16}"
        f"{'Chunks/sec':>16}"
        f"{'GPU Memory (MiB)':>22}"
    )

    print("-" * 85)

    for result in results:

        memory = (
            f"{result['peak_memory']:.2f}"
            if result["peak_memory"] is not None
            else "N/A"
        )

        print(
            f"{result['strategy']:<16}"
            f"{result['batch_size']:>12}"
            f"{result['avg_time']:>16.4f}"
            f"{result['avg_throughput']:>16.2f}"
            f"{memory:>22}"
        )


# Compare the best configurations

def compare_best_results(
    sequential_results,
    length_based_results,
    sorting_time,
    total_chunks
):

    best_sequential = max(
        sequential_results,
        key=lambda result: result["avg_throughput"]
    )

    best_length_based = max(
        length_based_results,
        key=lambda result: result["avg_throughput"]
    )

    speedup = (
        best_length_based["avg_throughput"]
        / best_sequential["avg_throughput"]
    )

    improvement = (speedup - 1) * 100

    # Include token-length calculation and sorting time

    end_to_end_time = (
        sorting_time
        + best_length_based["avg_time"]
    )

    end_to_end_throughput = (
        total_chunks / end_to_end_time
    )

    print("\n" + "=" * 60)
    print("BEST CONFIGURATIONS")
    print("=" * 60)

    print("\nBest Sequential Batching:")

    print(
        "Batch Size:",
        best_sequential["batch_size"]
    )

    print(
        f"Throughput: "
        f"{best_sequential['avg_throughput']:.2f} "
        f"chunks/sec"
    )

    print("\nBest Length-Based Batching:")

    print(
        "Batch Size:",
        best_length_based["batch_size"]
    )

    print(
        f"Throughput: "
        f"{best_length_based['avg_throughput']:.2f} "
        f"chunks/sec"
    )

    print("\nPerformance Comparison:")

    print(f"Speedup: {speedup:.2f}x")

    print(
        f"Throughput Improvement: "
        f"{improvement:.2f}%"
    )

    print(
        f"Length Calculation + Sorting Time: "
        f"{sorting_time:.4f} seconds"
    )

    print(
        f"Length-Based End-to-End Time: "
        f"{end_to_end_time:.4f} seconds"
    )

    print(
        f"End-to-End Throughput: "
        f"{end_to_end_throughput:.2f} chunks/sec"
    )


# Main execution

if __name__ == "__main__":

    chunks = list(
        islice(
            load_documents(INPUT_PATH),
            NUM_CHUNKS
        )
    )

    if not chunks:

        raise ValueError("No chunks found in input file")

    embedder = Embedder()

    print("Model:", embedder.model_name)
    print("Device:", embedder.device)
    print("Benchmark Chunks:", len(chunks))
    print("Trials per Configuration:", NUM_TRIALS)

    # Measure length calculation and sorting time

    sorting_start = time.perf_counter()

    sorted_chunks = sort_chunks_by_length(
        chunks,
        embedder.tokenizer
    )

    sorting_time = (
        time.perf_counter() - sorting_start
    )

    print(
        f"Length Calculation + Sorting Time: "
        f"{sorting_time:.4f} seconds"
    )

    # Benchmark sequential batching

    sequential_results = benchmark_strategy(
        embedder,
        chunks,
        "Sequential"
    )

    # Benchmark length-based batching

    length_based_results = benchmark_strategy(
        embedder,
        sorted_chunks,
        "Length-Based"
    )

    # Combine both results

    all_results = (
        sequential_results
        + length_based_results
    )

    print_summary(all_results)

    compare_best_results(
        sequential_results,
        length_based_results,
        sorting_time,
        len(chunks)
    )