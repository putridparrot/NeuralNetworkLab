using System.Diagnostics;

namespace NeuralNetworkLab.Training;

/// <summary>
/// Runs training on a background thread so the UI stays responsive. Subclasses do one unit of work at a time
/// (<see cref="Advance"/>) and publish an immutable picture of the state (<see cref="Publish"/>) for the UI to draw.
/// </summary>
public abstract class BackgroundTrainer : IDisposable
{
    private static readonly TimeSpan PublishEvery = TimeSpan.FromMilliseconds(30);
    private readonly object _gate = new();
    private int _waiting;
    private volatile CancellationTokenSource? _run;

    public bool IsRunning => _run is not null;

    /// <summary>How many units of work a second, or 0 for as fast as possible. Can change while running.</summary>
    public double UnitsPerSecond { get; set; }

    /// <summary>One unit of work. False when there's no point going on.</summary>
    protected abstract bool Advance();

    protected abstract void Publish();

    public void Start()
    {
        if (_run is not null)
        {
            return;
        }

        var run = new CancellationTokenSource();
        _run = run;
        _ = Task.Factory.StartNew(() => Loop(run), run.Token, TaskCreationOptions.LongRunning, TaskScheduler.Default);
    }

    public void Pause() => Interlocked.Exchange(ref _run, null)?.Cancel();

    /// <summary>Does something to the state between units of work, then publishes it.</summary>
    protected void WithState(Action action)
    {
        Interlocked.Increment(ref _waiting);
        try
        {
            lock (_gate)
            {
                action();
                Publish();
            }
        }
        finally
        {
            Interlocked.Decrement(ref _waiting);
        }
    }

    private void Loop(CancellationTokenSource run)
    {
        var sincePublish = Stopwatch.StartNew();
        var pace = Stopwatch.StartNew();
        while (!run.IsCancellationRequested)
        {
            // locks aren't fair: step aside for anyone waiting, or this loop would take the lock straight back
            while (Volatile.Read(ref _waiting) > 0)
            {
                Thread.Sleep(1);
            }

            bool more;
            lock (_gate)
            {
                if (run.IsCancellationRequested)
                {
                    break;
                }

                more = Advance();
                if (!more || sincePublish.Elapsed >= PublishEvery)
                {
                    Publish();
                    sincePublish.Restart();
                }
            }

            if (!more)
            {
                Interlocked.CompareExchange(ref _run, null, run);
                return;
            }

            if (UnitsPerSecond is > 0 and var speed)
            {
                var wait = TimeSpan.FromSeconds(1 / speed) - pace.Elapsed;
                if (wait > TimeSpan.Zero)
                {
                    run.Token.WaitHandle.WaitOne(wait);
                }
            }

            pace.Restart();
        }

        lock (_gate)
        {
            Publish(); // paused: show exactly where it got to
        }
    }

    public void Dispose()
    {
        Pause();
        GC.SuppressFinalize(this);
    }
}
