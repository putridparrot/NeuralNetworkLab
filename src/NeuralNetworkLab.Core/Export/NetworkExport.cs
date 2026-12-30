using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Export;

/// <summary>A trained network to take away: as C# that needs nothing else, or as JSON for any other program.</summary>
public static class NetworkExport
{
    private static readonly HashSet<string> Taken = ["values", "as", "is", "in", "if", "do", "for", "int", "out", "ref", "new", "try", "base", "bool", "byte", "case", "char", "else", "enum", "goto", "lock", "long", "null", "this", "true", "uint", "void", "break", "catch", "class", "const", "event", "false", "fixed", "float", "sbyte", "short", "throw", "ulong", "using", "while", "object", "string", "return", "double", "decimal", "default", "static", "public", "private", "switch", "params", "checked", "unsafe"];

    /// <summary>Whether every weight is a real number. After training blows up they aren't, and there's nothing worth keeping.</summary>
    public static bool IsPossible(DenseNetwork network) => network.Parameters.All(p => p.Values.All(float.IsFinite));

    /// <summary>A name that can be a class: "Two moons" becomes TwoMoons.</summary>
    public static string ClassName(string text)
    {
        var name = string.Concat(Words(text).Select(w => char.ToUpperInvariant(w[0]) + w[1..]));
        return name.Length == 0 ? "Network" : char.IsAsciiDigit(name[0]) ? $"Network{name}" : name;
    }

    public static string CSharp(string className, ExperimentSpec spec, Dataset data, DenseNetwork network, int epochs)
    {
        className = ClassName(className);
        var asks = NetworkUse.Asks(spec);
        var arguments = Arguments(asks);
        var inputs = spec.Group == ProblemGroup.Table ? arguments : spec.Features.Select(f => Expression(f, spec)).ToArray();
        var single = network.Output.NeuronCount == 1;
        var simple = network.Layers.Count == 1 && single;

        var code = new StringBuilder();
        code.AppendLine("using System;").AppendLine();
        code.AppendLine($"// {Plain(Problem.Name(spec.Problem))}, learnt in {epochs:N0} epochs. Made by Neural Network Lab.");
        foreach (var (ask, argument) in asks.Zip(arguments))
        {
            code.AppendLine($"// {argument}: {(Plain(ask.Name) == argument ? "" : $"\"{Plain(ask.Name)}\", ")}learnt from {Number(ask.Min)} to {Number(ask.Max)}. Outside that it's guessing.");
        }

        code.AppendLine($"public static class {className}").AppendLine("{");
        code.AppendLine($"    /// <summary>{(single ? "Gives" : "Gives, in order:")} {Meaning(spec, data)}.</summary>");
        code.AppendLine($"    public static float{(single ? "" : "[]")} Predict({string.Join(", ", arguments.Select(a => $"float {a}"))})").AppendLine("    {");
        if (simple)
        {
            var layer = network.Layers[0];
            var terms = inputs.Select((input, i) => $"{Literal(layer.Weights[0, i])} * {(input.Contains(" * ") && !input.StartsWith("MathF") ? $"({input})" : input)}");
            code.AppendLine($"        var z = {string.Join(" + ", terms.Append(Literal(layer.Biases[0, 0])))};");
            code.AppendLine($"        return {Formula(layer.Activation)};");
        }
        else
        {
            code.AppendLine($"        var values = new float[] {{ {string.Join(", ", inputs)} }};");
            for (var l = 0; l < network.Layers.Count; l++)
            {
                var activation = network.Layers[l].Activation;
                code.AppendLine(activation == ActivationKind.Softmax
                    ? $"        values = Softmax(Layer(values, Weights{l + 1}, Biases{l + 1}, z => z));"
                    : $"        values = Layer(values, Weights{l + 1}, Biases{l + 1}, z => {Formula(activation)});");
            }

            code.AppendLine($"        return values{(single ? "[0]" : "")};");
        }

        code.AppendLine("    }");
        if (!simple)
        {
            AppendLayers(code, network);
        }

        return code.AppendLine("}").ToString().ReplaceLineEndings("\n");
    }

    /// <summary>The network as numbers: each layer's activation, a list of weights per neuron, and a bias per neuron.</summary>
    public static string Json(ExperimentSpec spec, Dataset data, DenseNetwork network, int epochs) => JsonSerializer.Serialize(new
    {
        problem = Problem.Name(spec.Problem),
        epochs,
        inputs = data.InputNames,
        outputs = data.OutputNames,
        layers = network.Layers.Select(l => new
        {
            activation = Activation.Name(l.Activation),
            formula = Activation.Formula(l.Activation),
            weights = Enumerable.Range(0, l.NeuronCount).Select(n => Enumerable.Range(0, l.InputCount).Select(i => l.Weights[n, i]).ToArray()).ToArray(),
            biases = l.Biases.Values
        })
    }, new JsonSerializerOptions { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping });

    private static void AppendLayers(StringBuilder code, DenseNetwork network)
    {
        code.AppendLine().AppendLine("    // Each neuron: its bias, plus every input times its weight, then the layer's activation.");
        code.AppendLine("""
                private static float[] Layer(float[] inputs, float[][] weights, float[] biases, Func<float, float> activation)
                {
                    var outputs = new float[biases.Length];
                    for (var n = 0; n < outputs.Length; n++)
                    {
                        var sum = biases[n];
                        for (var i = 0; i < inputs.Length; i++)
                        {
                            sum += weights[n][i] * inputs[i];
                        }

                        outputs[n] = activation(sum);
                    }

                    return outputs;
                }
            """);
        if (network.Output.Activation == ActivationKind.Softmax)
        {
            code.AppendLine().AppendLine("""
                    // Scores to chances that add up to 1.
                    private static float[] Softmax(float[] scores)
                    {
                        var max = float.NegativeInfinity;
                        foreach (var score in scores)
                        {
                            max = MathF.Max(max, score);
                        }

                        var total = 0f;
                        for (var i = 0; i < scores.Length; i++)
                        {
                            scores[i] = MathF.Exp(scores[i] - max);
                            total += scores[i];
                        }

                        for (var i = 0; i < scores.Length; i++)
                        {
                            scores[i] /= total;
                        }

                        return scores;
                    }
                """);
        }

        for (var l = 0; l < network.Layers.Count; l++)
        {
            var layer = network.Layers[l];
            code.AppendLine().AppendLine($"    private static readonly float[][] Weights{l + 1} =").AppendLine("    {");
            for (var n = 0; n < layer.NeuronCount; n++)
            {
                code.AppendLine($"        new float[] {{ {string.Join(", ", Enumerable.Range(0, layer.InputCount).Select(i => Literal(layer.Weights[n, i])))} }},");
            }

            code.AppendLine("    };").AppendLine();
            code.AppendLine($"    private static readonly float[] Biases{l + 1} = {{ {string.Join(", ", layer.Biases.Values.Select(Literal))} }};");
        }
    }

    private static string Meaning(ExperimentSpec spec, Dataset data) => spec.Group switch
    {
        ProblemGroup.Curve => "y",
        _ when data.OutputNames.Count > 1 => string.Join(", ", data.OutputNames.Select(Plain)),
        ProblemGroup.Classification => "how likely it is to be blue",
        ProblemGroup.Gate => "the gate's answer: 0.5 or more means 1",
        _ => Plain(data.OutputNames[0])
    };

    private static string Expression(InputFeature feature, ExperimentSpec spec)
    {
        var x1 = spec.Group == ProblemGroup.Curve ? "x" : "x1";
        return feature switch
        {
            InputFeature.X1 => x1,
            InputFeature.X2 => "x2",
            InputFeature.X1Squared => $"{x1} * {x1}",
            InputFeature.X2Squared => "x2 * x2",
            InputFeature.X1TimesX2 => "x1 * x2",
            InputFeature.SinX1 => $"MathF.Sin(MathF.PI * {x1})",
            _ => "MathF.Sin(MathF.PI * x2)"
        };
    }

    /// <summary>The same sums as <see cref="Activation.Apply"/>, written out.</summary>
    private static string Formula(ActivationKind kind) => kind switch
    {
        ActivationKind.Sigmoid => "1 / (1 + MathF.Exp(-z))",
        ActivationKind.Tanh => "MathF.Tanh(z)",
        ActivationKind.ReLU => "MathF.Max(0, z)",
        ActivationKind.LeakyReLU => "z > 0 ? z : 0.01f * z",
        ActivationKind.Elu => "z > 0 ? z : MathF.Exp(z) - 1",
        ActivationKind.Gelu => "0.5f * z * (1 + MathF.Tanh(MathF.Sqrt(2 / MathF.PI) * (z + 0.044715f * z * z * z)))",
        _ => "z"
    };

    /// <summary>The asked values as C# names, all different: "Carry in" becomes carryIn.</summary>
    private static string[] Arguments(IReadOnlyList<AskedValue> asks)
    {
        var names = new List<string>();
        foreach (var ask in asks)
        {
            var name = ClassName(ask.Name.Replace('₁', '1').Replace('₂', '2'));
            name = char.ToLowerInvariant(name[0]) + name[1..];
            while (Taken.Contains(name) || names.Contains(name))
            {
                name += "_";
            }

            names.Add(name);
        }

        return [.. names];
    }

    private static IEnumerable<string> Words(string text) =>
        string.Concat(text.Select(c => char.IsAsciiLetterOrDigit(c) ? c : ' ')).Split(' ', StringSplitOptions.RemoveEmptyEntries);

    // names can come from a file someone else made: one that breaks out of its comment would become code
    private static string Plain(string text) => string.Concat(text.Select(c => char.IsLetterOrDigit(c) || c is ' ' or '-' or '.' ? c : ' ')).Trim();
    private static string Number(float value) => value.ToString(CultureInfo.InvariantCulture);
    private static string Literal(float value) => value < 0 ? $"({Number(value)}f)" : $"{Number(value)}f";
}
