using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>A finished run kept on the loss chart to compare with.</summary>
public sealed record KeptRun(int Number, ExperimentSpec Spec, TrainingSnapshot Result);

/// <summary>What the Lab page is working on. Lives as long as the app, so leaving the page doesn't lose it.</summary>
public sealed class LabState : IDisposable
{
    /// <summary>The chart has this many colours to give to kept runs.</summary>
    public const int MaxKept = 3;

    private readonly List<KeptRun> _kept = [];
    private int _lastNumber;

    public LabState() => Session = new TrainingSession(Spec) { UnitsPerSecond = Speed };

    public ExperimentSpec Spec { get; private set; } = new();
    public TrainingSession Session { get; private set; }
    public IReadOnlyList<KeptRun> Kept => _kept;

    /// <summary>Epochs a second, or 0 for as fast as it goes.</summary>
    public double Speed { get; private set; } = 30;

    public Lesson? Lesson { get; private set; }
    public int LessonStep { get; private set; }

    /// <summary>Whether the lesson step has been done (it stays done, whatever is changed afterwards).</summary>
    public bool LessonStepDone { get; private set; }

    /// <summary>The settings, the session or the lesson changed (not each epoch: read <see cref="TrainingSession.Current"/> for that).</summary>
    public event Action? Changed;

    /// <summary>Applies new settings: straight away if they can change mid-run, or by starting over.</summary>
    public void Change(ExperimentSpec spec)
    {
        spec = spec.Normalised();
        var restart = Spec.NeedsRestart(spec);
        Spec = spec;
        if (restart)
        {
            Replace(keepRunning: Session.IsRunning);
        }
        else
        {
            Session.Update(spec);
        }

        Changed?.Invoke();
    }

    /// <summary>Opens a saved experiment, trained as far as it was. Gives back whether what it had learnt could be used.</summary>
    public bool Open(ExperimentSpec spec, SavedRun? run)
    {
        TrainingSession? session = null;
        try
        {
            session = run is null ? null : new TrainingSession(spec, from: run) { UnitsPerSecond = Speed };
        }
        catch (Exception e) when (e is InvalidDataException or ArgumentException)
        {
            // from another version, or changed by hand: the settings can still be used
        }

        if (session is null)
        {
            Change(spec);
            return false;
        }

        Session.Dispose();
        (Spec, Session) = (spec.Normalised(), session);
        Changed?.Invoke();
        return true;
    }

    /// <summary>Back to untrained weights, with the same settings.</summary>
    public void Reset()
    {
        Replace(keepRunning: false);
        Changed?.Invoke();
    }

    public void SetSpeed(double speed)
    {
        Speed = speed;
        Session.UnitsPerSecond = speed;
        Changed?.Invoke();
    }

    public void ToggleRun()
    {
        if (Session.IsRunning)
        {
            Session.Pause();
        }
        else
        {
            Session.Start();
        }

        Changed?.Invoke();
    }

    public void Keep()
    {
        if (_kept.Count == MaxKept)
        {
            _kept.RemoveAt(0);
        }

        _kept.Add(new KeptRun(++_lastNumber, Spec, Session.Current));
        Changed?.Invoke();
    }

    public void Forget(KeptRun run)
    {
        _kept.Remove(run);
        Changed?.Invoke();
    }

    public void StartLesson(Lesson? lesson)
    {
        Lesson = lesson;
        _kept.Clear();
        GoToStep(0);
    }

    public void GoToStep(int step)
    {
        LessonStep = step;
        LessonStepDone = false;
        if (Lesson?.Steps[step].Setup is { } setup)
        {
            Session.Pause();
            Spec = setup;
            Replace(keepRunning: false);
        }

        Changed?.Invoke();
    }

    /// <summary>Looks at the run to see whether the lesson step is done. Called as the page draws it.</summary>
    public void CheckLesson()
    {
        if (!LessonStepDone && Lesson?.Steps[LessonStep] is { } step)
        {
            LessonStepDone = step.Done?.Invoke(Session.Current, Spec) ?? true;
        }
    }

    private void Replace(bool keepRunning)
    {
        Session.Dispose();
        Session = new TrainingSession(Spec) { UnitsPerSecond = Speed };
        if (keepRunning)
        {
            Session.Start();
        }
    }

    public void Dispose() => Session.Dispose();
}
