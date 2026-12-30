using System.Collections.Concurrent;
using NeuralNetworkLab.Datasets;

namespace NeuralNetworkLab.Training;

/// <summary>How one run of a sweep ended. The scores are on the test examples, or the training ones if none are held back.</summary>
/// <param name="Value">Which of the sweep's values it used.</param>
/// <param name="Right">The share it got right, or null for a problem with no right and wrong.</param>
/// <param name="BlewUp">Training ran away, so the scores mean nothing.</param>
/// <param name="Miss">How far off it is on average, in the file's own units, if the answer is an amount from a file.</param>
/// <param name="End">How it was left. Only for the first seed: the networks add up.</param>
public sealed record SweepRun(int Value, int Seed, double? Right, double Loss, bool BlewUp, IReadOnlyList<(double Epoch, double Loss)> Curve, double? Miss = null, TrainingSnapshot? End = null);

/// <summary>
/// Trains the same network with several values of one setting, each from several seeds, so that what the setting does
/// can be told apart from luck. Every value gets the same seeds. The runs share out the processor's cores, less two.
/// </summary>
public sealed class Sweep : IDisposable
{
    private readonly CancellationTokenSource _stop = new();
    private readonly object _gate = new();
    private volatile IReadOnlyList<SweepRun> _runs = [];
    private volatile string? _error;
    private volatile bool _running;

    public Sweep(SweepKind? kind, IReadOnlyList<SweepValue> values, int seeds, int epochs, Dataset? data = null)
    {
        Kind = kind;
        Values = values;
        Seeds = seeds;
        Epochs = epochs;
        Data = data;
        using var example = new TrainingSession(values[0].Spec, data);
        HasTest = example.Data.Test.Count > 0;
        IsClassification = example.Data.IsClassification;
    }

    /// <summary>The setting being tried, or null when whole experiments are being compared.</summary>
    public SweepKind? Kind { get; }
    public IReadOnlyList<SweepValue> Values { get; }
    public int Seeds { get; }
    public int Epochs { get; }
    public Dataset? Data { get; }

    /// <summary>Whether the scores are on examples held back from training.</summary>
    public bool HasTest { get; }

    public bool IsClassification { get; }
    public int Total => Values.Count * Seeds;
    public bool IsRunning => _running;

    /// <summary>The runs finished so far. A new list each time, so it can be compared to see whether there are more.</summary>
    public IReadOnlyList<SweepRun> Runs => _runs;

    public string? Error => _error;

    /// <summary>Does the runs that are left, in the background. The task ends when they're done or stopped.</summary>
    public Task Start()
    {
        if (_running || _stop.IsCancellationRequested)
        {
            return Task.CompletedTask;
        }

        _running = true;
        // seed by seed, so a sweep that's stopped early has tried every value about as often
        var queue = new ConcurrentQueue<(int Value, int Seed)>(Enumerable.Range(0, Seeds).SelectMany(s => Enumerable.Range(0, Values.Count).Select(v => (v, s))));
        var workers = Math.Clamp(Environment.ProcessorCount - 2, 1, Total);
        return Task.WhenAll(Enumerable.Range(0, workers).Select(_ => Task.Factory.StartNew(() => Work(queue), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)))
            .ContinueWith(_ => _running = false, TaskScheduler.Default);
    }

    /// <summary>Gives up on the runs in progress and keeps the finished ones.</summary>
    public void Stop() => _stop.Cancel();

    private void Work(ConcurrentQueue<(int Value, int Seed)> queue)
    {
        try
        {
            while (!_stop.IsCancellationRequested && queue.TryDequeue(out var next))
            {
                var spec = Values[next.Value].Spec;
                using var session = new TrainingSession(spec with { Seed = spec.Seed + next.Seed }, Data);
                session.TrainTo(Epochs, _stop.Token);
                if (_stop.IsCancellationRequested)
                {
                    return;
                }

                var end = session.Current;
                var run = new SweepRun(next.Value, next.Seed, end.TestAccuracy ?? end.TrainAccuracy, end.TestLoss ?? end.TrainLoss, end.Diverged,
                    end.History.Select(p => ((double)p.Epoch, p.Test ?? p.Train)).ToArray(),
                    SeriesReport.Make(end, spec)?.TypicalError ?? CsvReport.Make(end, spec, session.Data)?.TypicalError, next.Seed == 0 ? end : null);
                lock (_gate)
                {
                    _runs = [.. _runs, run];
                }
            }
        }
        catch (Exception e)
        {
            _error = e.Message; // nothing waits for these threads, so it would be lost
            _stop.Cancel();
        }
    }

    public void Dispose() => Stop();
}
