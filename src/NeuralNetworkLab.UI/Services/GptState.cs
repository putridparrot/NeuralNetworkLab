using NeuralNetworkLab.Language;

namespace NeuralNetworkLab.Services;

public sealed record ChatLine(bool FromUser, string Text);

/// <summary>What the Tiny GPT page is working on.</summary>
public sealed class GptState : TrainedPage
{
    private sealed record Saved(GptSpec Spec, string TextId, string? PastedText, SavedGpt Learnt);

    public const string OwnText = "own";
    private GptTrainingSession? _session;
    private SavedGpt? _saved;

    /// <param name="store">Where to keep what it learns, and a pasted text along with it.</param>
    public GptState(TrainingStore store) : base(store, "gpt")
    {
        if (Store.Open<Saved>(Name) is { Spec.Shape: not null, Learnt.Run: not null } saved && (saved.TextId == OwnText || TrainingTexts.All.Any(t => t.Id == saved.TextId)))
        {
            (Spec, TextId, PastedText, _saved) = (saved.Spec, saved.TextId, saved.PastedText ?? string.Empty, saved.Learnt);
        }
    }

    public GptSpec Spec { get; private set; } = new();
    public string TextId { get; private set; } = TrainingTexts.All[0].Id;
    public string PastedText { get; private set; } = string.Empty;

    public string Text => TextId == OwnText ? PastedText : TrainingTexts.All.First(t => t.Id == TextId).Text;

    /// <summary>Whether the text is made of "You:" and "Bot:" lines, so the model can be chatted to.</summary>
    public bool IsChat => Text.Contains(TrainingTexts.ChatUser) && Text.Contains($"\n{TrainingTexts.ChatBot}");

    public bool HasEnoughText => Text.Length >= GptTrainingSession.MinimumText(Spec.Shape);
    public GptTrainingSession? Session => _session ?? Make();
    public bool IsRunning => _session?.IsRunning ?? false;
    public List<ChatLine> Chat { get; } = [];

    public void Change(GptSpec spec)
    {
        var restart = spec.Shape != Spec.Shape || spec.Seed != Spec.Seed;
        Spec = spec;
        if (restart)
        {
            Reset();
        }
        else
        {
            _session?.Update(spec);
        }
    }

    public void ChooseText(string id)
    {
        TextId = id;
        Reset();
    }

    public void Paste(string text)
    {
        PastedText = text.ReplaceLineEndings("\n");
        TextId = OwnText;
        Reset();
    }

    public void Reset() => StartAgain(() =>
    {
        _session?.Dispose();
        (_session, _saved) = (null, null);
        Chat.Clear();
    });

    protected override object? Progress => _session is { } session ? (session.Current.Steps, Spec) : null;

    protected override bool Save() => _session?.Save() is { } learnt && Store.Save(Name, new Saved(Spec, TextId, TextId == OwnText ? PastedText : null, learnt));

    public override void Dispose() => _session?.Dispose();

    private GptTrainingSession? Make()
    {
        lock (Gate)
        {
            if (_session is not null)
            {
                return _session;
            }

            var saved = _saved;
            _saved = null;
            _session = Carry(saved?.Run, _ => new GptTrainingSession(Spec, Text, saved), () =>
            {
                Spec = saved is null ? Spec : new GptSpec(); // what was saved is no use, and that may be why
                return HasEnoughText ? new GptTrainingSession(Spec, Text) : null;
            });
            IsKept();
            return _session;
        }
    }
}
