using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Language;

namespace NeuralNetworkLab.Core.Tests;

public class LanguageTests
{
    [Fact]
    public void LearnsAShortTextByHeart()
    {
        const string text = "the cat sat on the mat. the dog sat on the log. ";
        using var session = new GptTrainingSession(new GptSpec { Shape = new GptShape(16, 32, 4, 1), LearningRate = 0.005f }, string.Concat(Enumerable.Repeat(text, 4)));
        for (var i = 0; i < 300; i++)
        {
            session.Step();
        }

        Assert.True(session.Current.Loss < 0.3, $"loss {session.Current.Loss}");
        var prompt = session.Tokeniser.Encode("the cat sat on");
        var written = session.Tokeniser.Decode(Sampler.Generate(session.Current.Model, prompt, 9, 0, 0, new Random(1)));
        // which of the two depends on a word at the very edge of its 16-character memory, so either will do
        Assert.Contains(written, new[] { " the mat.", " the log." });
    }

    [Fact]
    public void NeverSeesTheFuture()
    {
        var model = TinyGpt.Create(new GptShape(8, 16, 2, 2), 10, 1);
        var first = model.Forward([1, 2, 3, 4, 5]);
        var second = model.Forward([1, 2, 3, 9, 8]);
        for (var position = 0; position < 3; position++)
        {
            Assert.Equal(first.Scores.Row(position).ToArray(), second.Scores.Row(position).ToArray());
        }

        Assert.NotEqual(first.Scores.Row(3).ToArray(), second.Scores.Row(3).ToArray());
        foreach (var head in first.Attention.SelectMany(b => b))
        {
            for (var row = 0; row < 5; row++)
            {
                Assert.Equal(1, Enumerable.Range(0, 5).Sum(c => head[row, c]), 4);
                Assert.All(Enumerable.Range(row + 1, 4 - row), c => Assert.Equal(0, head[row, c]));
            }
        }
    }

    [Fact]
    public void TheSameSeedGivesTheSameRun()
    {
        double Run()
        {
            using var session = new GptTrainingSession(new GptSpec { Shape = new GptShape(12, 16, 2, 1) }, TrainingTexts.All[1].Text);
            for (var i = 0; i < 20; i++)
            {
                session.Step();
            }

            return session.Current.Loss;
        }

        Assert.Equal(Run(), Run());
    }

    [Fact]
    public void TextsAndTokensRoundTrip()
    {
        foreach (var text in TrainingTexts.All)
        {
            var tokeniser = new Tokeniser(text.Text);
            Assert.Equal(text.Text, tokeniser.Decode(tokeniser.Encode(text.Text)));
        }

        Assert.Contains(TrainingTexts.ChatUser, TrainingTexts.All[0].Text);
    }

    [Fact]
    public void TemperatureAndTopKShapeTheChances()
    {
        float[] scores = [1, 2, 3];
        Assert.Equal([0, 0, 1], Sampler.Probabilities(scores, 0, 0));
        Assert.True(Sampler.Probabilities(scores, 0.5f, 0)[2] > Sampler.Probabilities(scores, 2, 0)[2]);
        Assert.Equal(0, Sampler.Probabilities(scores, 1, 2)[0]);
        Assert.Equal(1, Sampler.Probabilities(scores, 1, 2).Sum(), 4);
    }

    [Fact]
    public void DrawingsLookLikeTheDataset()
    {
        // a ring near one corner of the pad fills the frame and leaves the middle empty
        var ring = Enumerable.Range(0, 41).Select(i => (0.2f + 0.1f * MathF.Cos(i * MathF.Tau / 40), 0.25f + 0.15f * MathF.Sin(i * MathF.Tau / 40))).ToArray();
        var image = DigitDrawing.ToImage([ring]);
        Assert.True(image[3 * 8 + 3] < 0.1f);
        Assert.True(image[3] > 0.5f);
        Assert.True(image[7 * 8 + 3] > 0.5f);
        Assert.All(image, v => Assert.InRange(v, 0, 1));

        // however wide the drawing, the outer columns stay empty, as they are in the dataset
        var wide = DigitDrawing.ToImage([[(0, 0), (1, 0)], [(0, 0.5f), (1, 0.5f)]]);
        Assert.All(Enumerable.Range(0, 8), y => Assert.Equal((0, 0), (wide[y * 8], wide[y * 8 + 7])));
        Assert.All(DigitDrawing.ToImage([]), v => Assert.Equal(0, v));

        // a plain line gets as much ink as the dataset's 1s, but a dot doesn't fill the frame
        Assert.True(DigitDrawing.ToImage([[(0.5f, 0.2f), (0.5f, 0.8f)]]).Sum() >= 15);
        Assert.InRange(DigitDrawing.ToImage([[(0.5f, 0.5f), (0.5f, 0.5f)]]).Sum(), 0.5f, 6);
    }
}
