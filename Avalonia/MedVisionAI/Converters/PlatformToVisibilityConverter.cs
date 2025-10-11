using Avalonia.Data.Converters;
using System;
using System.Globalization;
using System.Linq;

namespace MedVisionAI.Converters
{
    public class PlatformToVisibilityConverter: IValueConverter
    {
        public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
        {
            if (parameter is string platforms)
            {
                var allowedPlatforms = platforms.Split(',', StringSplitOptions.RemoveEmptyEntries)
                                               .Select(p => p.Trim())
                                               .ToArray();

                string currentPlatform;

                if (OperatingSystem.IsWindows())
                    currentPlatform = "Windows";
                else if (OperatingSystem.IsLinux())
                    currentPlatform = "Linux";
                else if (OperatingSystem.IsMacOS())
                    currentPlatform = "MacOS";
                else if (OperatingSystem.IsBrowser())
                    currentPlatform = "Web";
                else if (OperatingSystem.IsAndroid())
                    currentPlatform = "Android";
                else if (OperatingSystem.IsIOS())
                    currentPlatform = "IOS";
                else
                    currentPlatform = "Unknown";

                return allowedPlatforms.Any(p => string.Equals(p, currentPlatform, StringComparison.OrdinalIgnoreCase));
            }

            return false;
        }

        public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) => throw new NotImplementedException();
    }
}
