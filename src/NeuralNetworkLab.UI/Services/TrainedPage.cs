using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>When a page's network was last saved, and how far it had got.</summary>
public sealed record OpenedRun(DateTimeOffset When, long Steps);

/// <summary>A page whose network is kept when the app closes, so it opens again still trained.</summary>
public abstract class TrainedPage(TrainingStore store, string name) : IDisposable
{
    private object? _kept;

    /// <summary>Held while the session is being saved, made or replaced.</summary>
    protected object Gate { get; } = new();

    protected TrainingStore Store { get; } = store;
    protected string Name { get; } = name;

    /// <summary>The run this carried on from, if it was opened from a file and hasn't been reset since.</summary>
    public OpenedRun? Opened { get; private set; }

    /// <summary>Something that changes whenever there's more to save, or null if there's nothing.</summary>
    protected abstract object? Progress { get; }

    /// <summary>Saves what has been learnt. False if there was nothing to save, or it couldn't be.</summary>
    protected abstract bool Save();

    /// <summary>Saves what has been learnt, unless that's been done since it last changed. From any thread.</summary>
    public void Keep()
    {
        lock (Gate)
        {
            if (Progress is { } now && !now.Equals(_kept) && Save())
            {
                _kept = now;
            }
        }
    }

    /// <summary>Does something that loses what was learnt, here and in the file.</summary>
    protected void StartAgain(Action change)
    {
        lock (Gate)
        {
            change();
            Store.Delete(Name);
            (_kept, Opened) = (null, null);
        }
    }

    /// <summary>
    /// Makes a session that carries on from what was saved, or a new one if there's nothing saved or it doesn't fit. A file
    /// that's damaged, or from another version, mustn't stop the page from opening.
    /// </summary>
    protected TSession Carry<TSession>(SavedRun? saved, Func<SavedRun, TSession> carryOn, Func<TSession> fresh)
    {
        if (saved is null)
        {
            return fresh();
        }

        try
        {
            var session = carryOn(saved);
            Opened = new OpenedRun(saved.When, saved.Steps);
            return session;
        }
        catch (Exception)
        {
            return fresh();
        }
    }

    /// <summary>Counts what's there now as saved, so that only opening it doesn't make it look newer.</summary>
    protected void IsKept() => _kept = Progress;

    public abstract void Dispose();
}

/// <summary>Saves every page's network now and then, and when the app closes.</summary>
public sealed class TrainingKeeper(TrainingStore store, DigitsState digits, DigitMapState map, DiffusionState drawing, GameState game, WordState words, GptState gpt) : IDisposable
{
    private static readonly TimeSpan Every = TimeSpan.FromSeconds(20);
    private Timer? _timer;

    public string? Error => store.Error;

    /// <summary>Begins saving. Until then nothing is, so tests and screenshots don't affect each other.</summary>
    public void Start() => _timer ??= new Timer(_ => KeepAll(), null, Every, Every);

    public void KeepAll()
    {
        foreach (TrainedPage page in (TrainedPage[])[digits, map, drawing, game, words, gpt])
        {
            page.Keep();
        }
    }

    public void Dispose() => _timer?.Dispose();
}
