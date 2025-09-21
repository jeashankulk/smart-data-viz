# AI Data Visualization Chatbot

A clean, organized system for generating data visualizations using AI - similar to PandasAI.

## Quick Start

```bash
python main.py
```

## Usage Examples

### File-Based Visualizations
These queries create organized files in the `visualizations/` folder:

- `"Create a bar chart of crashes by borough"`
- `"Generate a pie chart of contributing factors"`  
- `"Create an interactive map of Manhattan crashes"`
- `"Show me a line chart of crashes over time"`

### Text-Only Responses  
These queries display only text/numbers in the terminal:

- `"How many crashes happened in Brooklyn?"`
- `"What is the total number of crashes?"`
- `"Show me crash statistics for Queens"`

## File Organization

All visualizations are automatically saved to organized folders:

```
visualizations/
├── bar_charts/      # Bar chart PNG files
├── pie_charts/      # Pie chart PNG files  
├── line_charts/     # Line chart PNG files
├── scatter_plots/   # Scatter plot PNG files
├── histograms/      # Histogram PNG files
├── maps/           # Interactive HTML maps
└── tables/         # Exported table files
```

## File Naming

Files are automatically named with descriptive names and timestamps:
- `crashes_by_borough_20241201_143022.png`
- `manhattan_crashes_map_20241201_143156.html`
- `contributing_factors_20241201_143301.png`

## Core Files

- `main.py` - Main chatbot interface
- `smart_viz_generator.py` - AI-powered visualization creation
- `simple_viz_engine.py` - Text-only terminal display  
- `agentic_ai_system.py` - Multi-agent AI coordination
- `ai_generator.py` - AI code generation
- `code_executor.py` - Safe code execution
- `data_processor.py` - Data loading and processing

## Requirements

- Python 3.9+
- OpenAI API key in `.env` file
- CSV data file (defaults to `Data.csv`)

That's it! Clean, organized, and ready to use. 🎉