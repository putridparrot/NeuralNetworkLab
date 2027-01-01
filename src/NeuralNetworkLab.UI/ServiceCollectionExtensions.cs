using Microsoft.Extensions.DependencyInjection;
using Microsoft.FluentUI.AspNetCore.Components;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab;

public static class ServiceCollectionExtensions
{
    /// <summary>Registers everything the UI needs, whatever hosts it.</summary>
    /// <param name="services">The host's services.</param>
    /// <param name="dataFolder">Where settings, saved experiments, drawn digits and trained networks go.</param>
    public static IServiceCollection AddNeuralNetworkLabUI(this IServiceCollection services, string dataFolder)
    {
        services.AddFluentUIComponents();
        services.AddSingleton(new SettingsService(Path.Combine(dataFolder, "settings.json")));
        services.AddSingleton(new ExperimentLibrary(Path.Combine(dataFolder, "experiments")));
        services.AddSingleton(new NetworkFiles(Path.Combine(dataFolder, "exports")));
        services.AddSingleton(new OwnDigits(Path.Combine(dataFolder, "digits.json")));
        services.AddSingleton(new TrainingStore(Path.Combine(dataFolder, "trained")));
        services.AddSingleton<TrainingKeeper>();
        services.AddSingleton<WebLinks>();
        services.AddSingleton<ThemeState>();
        // one of each for the whole app, so a run carries on while another page is open
        services.AddSingleton<LabState>();
        services.AddSingleton<DigitsState>();
        services.AddSingleton<FoolState>();
        services.AddSingleton<DigitMapState>();
        services.AddSingleton<DiffusionState>();
        services.AddSingleton<GameState>();
        services.AddSingleton<RecallState>();
        services.AddSingleton<WordState>();
        services.AddSingleton<GptState>();
        services.AddSingleton<SweepState>();
        services.AddSingleton<CompareState>();
        return services;
    }
}
