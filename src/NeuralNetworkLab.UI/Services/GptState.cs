using NeuralNetworkLab.Language;

namespace NeuralNetworkLab.Services;

public sealed record ChatLine(bool FromUser, string Text);

/// <summary>What the Tiny GPT page is working on.</summary>
public sealed class GptState : IDisposable
{
    public const string OwnText = "own";
    private GptTrainingSession? _session;

    public GptSpec Spec { get; private set; } = new();
    public string TextId { get; private set; } = TrainingTexts.All[0].Id;
    public string PastedText { get; private set; } = string.Empty;

    public string Text => TextId == OwnText ? PastedText : TrainingTexts.All.First(t => t.Id == TextId).Text;

    /// <summary>Whether the text is made of "You:" and "Bot:" lines, so the model can be chatted to.</summary>
    public bool IsChat => Text.Contains(TrainingTexts.ChatUser) && Text.Contains($"\n{TrainingTexts.ChatBot}");

    public bool HasEnoughText => Text.Length >= GptTrainingSession.MinimumText(Spec.Shape);
    public GptTrainingSession? Session => _session ??= HasEnoughText ? new GptTrainingSession(Spec, Text) : null;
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

    public void Reset()
    {
        _session?.Dispose();
        _session = null;
        Chat.Clear();
    }

    public void Dispose() => _session?.Dispose();
}
