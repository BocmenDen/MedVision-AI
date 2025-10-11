using Avalonia.Data.Converters;
using System;
using System.Globalization;

namespace MedVisionAI.Converters
{
    public class StateToEmojiConverter : IValueConverter
    {
        public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
        {
            if (value is int state)
            {
                return state switch
                {
                    0 => "✅",
                    1 => "⚠️",
                    2 => "🚨",
                    _ => ""
                };
            }
            return "";
        }

        public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => throw new NotImplementedException();
    }
}