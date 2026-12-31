using System.Runtime.InteropServices;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;

namespace NeuralNetworkLab.Training;

/// <summary>What a network has learnt so far, to keep in a file and carry on from later.</summary>
/// <param name="When">When it was saved.</param>
/// <param name="Steps">Batches it has learnt from (games, for the game).</param>
/// <param name="Weights">Each of its parameters, in order: 4 bytes a number.</param>
/// <param name="OptimiserMemories">What the optimiser remembered. Starting that again would send a trained network off course for a while.</param>
/// <param name="HistoryEvery">How far apart the points in <paramref name="History"/> had become.</param>
public sealed record SavedRun(DateTimeOffset When, long Steps, int Epoch, IReadOnlyList<byte[]> Weights, OptimiserKind Optimiser, int OptimiserSteps,
    IReadOnlyList<IReadOnlyList<byte[]>> OptimiserMemories, IReadOnlyList<LossPoint> History, int HistoryEvery)
{
    internal static SavedRun Of(IReadOnlyList<Parameter> parameters, OptimiserKind kind, Optimiser optimiser, long steps, int epoch, IReadOnlyList<LossPoint> history, int historyEvery) =>
        new(DateTimeOffset.Now, steps, epoch, parameters.Select(p => Bytes(p.Values)).ToArray(), kind, optimiser.Steps,
            optimiser.Memories.Select(m => (IReadOnlyList<byte[]>)m.Select(Bytes).ToArray()).ToArray(), history.ToArray(), historyEvery);

    /// <summary>Puts the weights into a network of the same shape.</summary>
    /// <exception cref="InvalidDataException">They're from a network of another shape, or damaged.</exception>
    internal void CopyTo(IReadOnlyList<Parameter> parameters)
    {
        if (Weights is null || History is null || HistoryEvery < 1 || Steps < 0 || Epoch < 0)
        {
            throw new InvalidDataException("Part of what was learnt is missing.");
        }

        var values = Numbers(Weights, parameters);
        for (var p = 0; p < parameters.Count; p++)
        {
            values[p].CopyTo(parameters[p].Values, 0);
        }
    }

    /// <summary>The optimiser as it was.</summary>
    /// <exception cref="InvalidDataException">It's for a network of another shape, or damaged.</exception>
    internal Optimiser RestoreOptimiser(IReadOnlyList<Parameter> parameters)
    {
        var optimiser = Optimisers.Optimiser.Create(Optimiser);
        if (OptimiserMemories is { Count: > 0 })
        {
            optimiser.Restore(OptimiserSteps, OptimiserMemories.Select(m => Numbers(m, parameters)).ToArray());
        }

        return optimiser;
    }

    private static float[][] Numbers(IReadOnlyList<byte[]> saved, IReadOnlyList<Parameter> parameters)
    {
        if (saved is null || saved.Count != parameters.Count || saved.Zip(parameters).Any(p => p.First?.Length != p.Second.Count * sizeof(float)))
        {
            throw new InvalidDataException("What was learnt doesn't fit this network.");
        }

        var numbers = saved.Select(b => MemoryMarshal.Cast<byte, float>(b).ToArray()).ToArray();
        return numbers.All(n => n.All(float.IsFinite)) ? numbers : throw new InvalidDataException("What was learnt is damaged.");
    }

    private static byte[] Bytes(float[] numbers) => MemoryMarshal.AsBytes(numbers.AsSpan()).ToArray();
}
