using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>One of the two experiments being compared.</summary>
/// <param name="Name">What it was saved as, or <see cref="CompareState.FromLab"/>.</param>
/// <param name="Error">Why it couldn't be opened.</param>
public sealed record ComparedExperiment(string Name, ExperimentSpec? Spec, string? Error)
{
    public string Title => Name == CompareState.FromLab ? "The Lab now" : Name;
}

/// <summary>Two experiments trained side by side. It's a sweep, but of whole experiments rather than one setting.</summary>
public sealed record ComparisonRun(ComparedExperiment First, ComparedExperiment Second, Comparison Comparison, Sweep Sweep);

/// <summary>What the Compare page is set to compare, and the last comparison.</summary>
public sealed class CompareState(LabState lab, ExperimentLibrary library) : IDisposable
{
    /// <summary>Stands for whatever is on the Lab page. Nothing can be saved without a name, so no saved one is called this.</summary>
    public const string FromLab = "";

    private bool _starting;

    /// <summary>What there is to choose from.</summary>
    public IReadOnlyList<string> Names { get; private set; } = [FromLab];

    public ComparedExperiment First { get; private set; } = new(FromLab, null, null);
    public ComparedExperiment Second { get; private set; } = new(FromLab, null, null);

    /// <summary>The two side by side, or null if either couldn't be opened.</summary>
    public Comparison? Comparison { get; private set; }

    public int Seeds { get; set; } = 5;
    public int Epochs { get; set; } = 100;
    public bool ByLoss { get; set; }
    public ComparisonRun? Run { get; private set; }

    public bool CanStart => !_starting && Comparison is { WhyNot: null } && Run is not { Sweep.IsRunning: true };

    /// <summary>Reads the experiments again. They may have been changed on the Lab page, or saved, since this page was last open.</summary>
    public void Refresh()
    {
        Names = [FromLab, .. library.Names()];
        if (First.Name == Second.Name || !Names.Contains(First.Name) || !Names.Contains(Second.Name))
        {
            // two saved ones, or the only one and the Lab's
            (First, Second) = Names.Count > 2 ? (Open(Names[1]), Open(Names[2])) : (Open(Names[^1]), Open(FromLab));
        }
        else
        {
            (First, Second) = (Open(First.Name), Open(Second.Name));
        }

        Compare();
    }

    /// <summary>Chooses one of the two. Choosing the one on the other side swaps them.</summary>
    public void ChooseFirst(string name) => Choose(name, name == Second.Name ? First.Name : Second.Name);

    /// <inheritdoc cref="ChooseFirst"/>
    public void ChooseSecond(string name) => Choose(name == First.Name ? Second.Name : First.Name, name);

    private void Choose(string first, string second)
    {
        (First, Second) = (Open(first), Open(second));
        Compare();
    }

    public async Task StartAsync()
    {
        if (!CanStart)
        {
            return;
        }

        var (first, second, comparison, seeds, epochs) = (First, Second, Comparison!, Seeds, Epochs);
        _starting = true;
        try
        {
            var sweep = await Task.Run(() => new Sweep(null, [new SweepValue(first.Title, comparison.First), new SweepValue(second.Title, comparison.Second)], seeds, epochs));
            Run?.Sweep.Dispose();
            Run = null;
            if (ReferenceEquals(comparison, Comparison)) // unless something else was chosen meanwhile
            {
                Run = new ComparisonRun(first, second, comparison, sweep);
                _ = sweep.Start();
            }
        }
        finally
        {
            _starting = false;
        }
    }

    /// <summary>Puts one of them on the Lab page, just as it was saved.</summary>
    public void Use(ComparedExperiment experiment)
    {
        if (experiment.Spec is { } spec)
        {
            lab.Change(spec);
        }
    }

    private ComparedExperiment Open(string name)
    {
        if (name == FromLab)
        {
            return new ComparedExperiment(name, lab.Spec, null);
        }

        var (spec, error) = library.Load(name);
        return new ComparedExperiment(name, spec, error);
    }

    private void Compare()
    {
        Comparison = First.Spec is { } first && Second.Spec is { } second ? Comparison.Of(first, second) : null;
        // the last results stay only while they're still about these two
        if (Run is { } run && !(Comparison is not null && run.First.Name == First.Name && run.Second.Name == Second.Name
            && run.Comparison.First.IsSameAs(Comparison.First) && run.Comparison.Second.IsSameAs(Comparison.Second)))
        {
            run.Sweep.Dispose();
            Run = null;
        }
    }

    public void Dispose() => Run?.Sweep.Dispose();
}
