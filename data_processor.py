"""
Universal Data Processor - Loads and analyzes any CSV dataset
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
import warnings

warnings.filterwarnings('ignore')


class DataProcessor:
    """Universal processor for CSV datasets"""
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = pd.DataFrame()
        self.column_types = {}
        self.load_and_analyze_data()
    
    def load_and_analyze_data(self):
        """Load CSV and perform intelligent data cleaning and analysis"""
        try:
            # Load data with error handling for different encodings
            try:
                self.df = pd.read_csv(self.csv_path, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    self.df = pd.read_csv(self.csv_path, encoding='latin1')
                except UnicodeDecodeError:
                    self.df = pd.read_csv(self.csv_path, encoding='cp1252')

            # Clean column names
            self.df.columns = self.df.columns.str.strip()

            # Intelligent data cleaning
            self.clean_data()

            # Analyze column types (after cleaning)
            self.analyze_column_types()

            # Convert data types optimally
            self.optimize_data_types()

            # Convert date columns
            self.convert_date_columns()

            # Show loading completion with timing
            print(f"✅ Loaded dataset: {len(self.df):,} rows, {len(self.df.columns)} columns")
            print(f"💾 Memory usage: {self.df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

        except Exception as e:
            raise Exception(f"Error loading CSV file: {str(e)}")

    def clean_data(self):
        """Intelligent data cleaning to handle messy real-world data"""
        print("🧹 Cleaning data...")

        for column in self.df.columns:
            if self.df[column].dtype == 'object':  # Text columns
                # Clean common missing value indicators
                self.df[column] = self.df[column].replace({
                    's': np.nan,  # SAT dataset specific
                    'S': np.nan,
                    'N/A': np.nan,
                    'n/a': np.nan,
                    'NULL': np.nan,
                    'null': np.nan,
                    '': np.nan,
                    ' ': np.nan,
                    '#N/A': np.nan,
                    '#NULL!': np.nan,
                    'NaN': np.nan,
                    'nan': np.nan,
                    '-': np.nan,
                    '--': np.nan,
                    '?': np.nan,
                    'Unknown': np.nan,
                    'UNKNOWN': np.nan
                })

                # Try to convert to numeric if possible
                if self._looks_like_numeric(self.df[column]):
                    self.df[column] = pd.to_numeric(self.df[column], errors='coerce')

    def _looks_like_numeric(self, series: pd.Series) -> bool:
        """Check if a text column actually contains numeric data"""
        # Sample non-null values
        sample = series.dropna().astype(str)
        if len(sample) == 0:
            return False

        # Take a sample for performance
        sample = sample.sample(min(100, len(sample)))

        # Count how many look like numbers
        numeric_count = 0
        for value in sample:
            # Remove common thousands separators and whitespace
            cleaned = value.replace(',', '').replace(' ', '').strip()
            try:
                float(cleaned)
                numeric_count += 1
            except ValueError:
                continue

        # If >80% look like numbers, consider it numeric
        return (numeric_count / len(sample)) > 0.8

    def optimize_data_types(self):
        """Optimize data types for memory and performance"""
        for column in self.df.columns:
            if self.df[column].dtype in ['int64', 'float64']:
                # Optimize numeric types
                if self.df[column].dtype == 'int64':
                    # Check if we can use smaller integer types
                    min_val = self.df[column].min()
                    max_val = self.df[column].max()

                    if min_val >= -128 and max_val <= 127:
                        self.df[column] = self.df[column].astype('int8')
                    elif min_val >= -32768 and max_val <= 32767:
                        self.df[column] = self.df[column].astype('int16')
                    elif min_val >= -2147483648 and max_val <= 2147483647:
                        self.df[column] = self.df[column].astype('int32')

                elif self.df[column].dtype == 'float64':
                    # Use float32 if precision allows
                    self.df[column] = pd.to_numeric(self.df[column], downcast='float')

            elif self.df[column].dtype == 'object':
                # Optimize categorical data
                unique_ratio = self.df[column].nunique() / len(self.df)
                if unique_ratio < 0.5:  # If less than 50% unique values
                    self.df[column] = self.df[column].astype('category')
    
    def analyze_column_types(self):
        """Analyze and categorize column types"""
        self.column_types = {
            'numeric': [],
            'categorical': [], 
            'date': [],
            'text': [],
            'binary': []
        }
        
        for column in self.df.columns:
            col_data = self.df[column].dropna()
            
            if len(col_data) == 0:
                self.column_types['text'].append(column)
                continue
            
            # Check if numeric
            if pd.api.types.is_numeric_dtype(col_data):
                self.column_types['numeric'].append(column)
                continue
            
            # Check if date-like
            if self.is_date_column(col_data):
                self.column_types['date'].append(column)
                continue
            
            # Check if binary (True/False, Yes/No, etc.)
            unique_vals = col_data.unique()
            if len(unique_vals) == 2:
                self.column_types['binary'].append(column)
                continue
            
            # Check if categorical (reasonable number of unique values)
            unique_count = len(unique_vals)
            total_count = len(col_data)
            
            if unique_count < 50 or (unique_count / total_count) < 0.05:
                self.column_types['categorical'].append(column)
            else:
                self.column_types['text'].append(column)
    
    def is_date_column(self, col_data: pd.Series) -> bool:
        """Check if column contains date-like data"""
        # Sample a few values to test
        sample_size = min(50, len(col_data))  # Smaller sample for performance
        sample_data = col_data.sample(sample_size) if len(col_data) > sample_size else col_data
        
        # Only check columns with clear date indicators in the name first
        col_name_lower = col_data.name.lower() if col_data.name else ""
        if not any(word in col_name_lower for word in ['date', 'time', 'created', 'updated', 'timestamp']):
            # If column name doesn't suggest it's a date, be very strict
            return False
        
        date_indicators = [
            '/', '-', ':', 'AM', 'PM', 'am', 'pm',
            '2019', '2020', '2021', '2022', '2023', '2024', '2025'
        ]
        
        # Check if values contain date indicators
        date_like_count = 0
        for val in sample_data.astype(str):
            if any(indicator in val for indicator in date_indicators):
                date_like_count += 1
        
        # If more than 80% of values look date-like (more strict)
        return (date_like_count / len(sample_data)) > 0.8
    
    def convert_date_columns(self):
        """Convert identified date columns to datetime"""
        for col in self.column_types['date'].copy():  # Use copy() to avoid modification during iteration
            try:
                # For large datasets, be more selective about date conversion
                # Sample first 1000 rows to check if conversion is feasible
                sample_data = self.df[col].dropna().head(1000)
                if len(sample_data) == 0:
                    continue
                
                # Special handling for time-only columns
                col_name_lower = col.lower()
                if 'time' in col_name_lower and 'date' not in col_name_lower:
                    # This looks like a time-only column (e.g. "2:39")
                    # Check if values look like time-only format
                    sample_val = str(sample_data.iloc[0])
                    if ':' in sample_val and len(sample_val.split(':')) == 2 and len(sample_val) < 10:
                        print(f"⏰ Skipping {col}: appears to be time-only format (use with date column)")
                        # Move to text category - AI will handle time parsing
                        self.column_types['date'].remove(col)  
                        self.column_types['text'].append(col)
                        continue
                
                # Try to convert sample first
                pd.to_datetime(sample_data, errors='raise')
                
                # If sample works, convert full column with optimized settings
                print(f"🔄 Converting {col} to datetime...")
                import time
                start_time = time.time()
                self.df[col] = pd.to_datetime(self.df[col], errors='coerce', infer_datetime_format=True)
                end_time = time.time()
                print(f"✅ Converted {col} to datetime ({end_time - start_time:.1f}s)")
                
            except Exception as e:
                print(f"⚠️  Skipping date conversion for {col}: not a valid date format")
                # Move to text category if conversion fails
                self.column_types['date'].remove(col)
                self.column_types['text'].append(col)
    
    def get_data_overview(self) -> Dict[str, Any]:
        """Get comprehensive data overview"""
        overview = {
            'rows': len(self.df),
            'columns': list(self.df.columns),
            'numeric_columns': self.column_types['numeric'],
            'categorical_columns': self.column_types['categorical'],
            'date_columns': self.column_types['date'],
            'text_columns': self.column_types['text'],
            'binary_columns': self.column_types['binary']
        }
        
        # Add sample data for each column type
        overview['sample_data'] = {}
        
        for col_type, columns in self.column_types.items():
            if columns:
                sample_col = columns[0]
                sample_values = self.df[sample_col].dropna().head(3).tolist()
                overview['sample_data'][col_type] = {
                    'column': sample_col,
                    'sample_values': sample_values
                }
        
        return overview
    
    def get_schema_description(self) -> str:
        """Generate detailed schema description for AI"""
        description = f"""
Dataset Information:
- File: {self.csv_path}
- Shape: {self.df.shape[0]} rows, {self.df.shape[1]} columns
- Memory usage: {self.df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB

Column Analysis:
"""
        
        # Add details for each column type
        for col_type, columns in self.column_types.items():
            if columns:
                description += f"\\n{col_type.upper()} COLUMNS ({len(columns)}):\\n"
                for col in columns:
                    non_null_count = self.df[col].count()
                    null_percentage = ((len(self.df) - non_null_count) / len(self.df)) * 100
                    
                    description += f"  - {col}: {non_null_count} non-null ({null_percentage:.1f}% missing)"
                    
                    if col_type == 'numeric':
                        try:
                            mean_val = self.df[col].mean()
                            min_val = self.df[col].min()
                            max_val = self.df[col].max()
                            description += f" [range: {min_val:.2f} to {max_val:.2f}, mean: {mean_val:.2f}]"
                        except:
                            pass
                    elif col_type == 'categorical':
                        unique_count = self.df[col].nunique()
                        top_values = self.df[col].value_counts().head(3).to_dict()
                        description += f" [{unique_count} unique values, top: {list(top_values.keys())}]"
                    
                    description += "\\n"
        
        # Add data quality notes
        description += f"""
Data Quality:
- Total missing values: {self.df.isnull().sum().sum()}
- Completely empty rows: {self.df.isnull().all(axis=1).sum()}
- Duplicate rows: {self.df.duplicated().sum()}

Sample Records (first 3):
{self.df.head(3).to_string()}
"""
        
        return description
    
    def get_column_suggestions(self, query: str) -> List[str]:
        """Suggest relevant columns based on user query"""
        query_lower = query.lower()
        suggested_columns = []
        
        # Keyword matching for different column types
        keywords = {
            'time': self.column_types['date'],
            'date': self.column_types['date'], 
            'when': self.column_types['date'],
            'count': self.column_types['numeric'] + self.column_types['categorical'],
            'number': self.column_types['numeric'],
            'amount': self.column_types['numeric'],
            'sum': self.column_types['numeric'],
            'average': self.column_types['numeric'],
            'category': self.column_types['categorical'],
            'type': self.column_types['categorical'],
            'group': self.column_types['categorical']
        }
        
        for keyword, columns in keywords.items():
            if keyword in query_lower:
                suggested_columns.extend(columns)
        
        # Also check for direct column name mentions
        for column in self.df.columns:
            if column.lower() in query_lower:
                suggested_columns.append(column)
        
        return list(set(suggested_columns))  # Remove duplicates
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics for the dataset"""
        stats = {
            'dataset_overview': {
                'total_rows': len(self.df),
                'total_columns': len(self.df.columns),
                'missing_values': self.df.isnull().sum().sum(),
                'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024 / 1024
            },
            'column_types': {
                col_type: len(columns) for col_type, columns in self.column_types.items()
            }
        }
        
        # Add numeric summary
        if self.column_types['numeric']:
            numeric_df = self.df[self.column_types['numeric']]
            stats['numeric_summary'] = numeric_df.describe().to_dict()
        
        # Add categorical summary  
        if self.column_types['categorical']:
            categorical_summary = {}
            for col in self.column_types['categorical'][:5]:  # Limit to first 5
                value_counts = self.df[col].value_counts().head(5).to_dict()
                categorical_summary[col] = {
                    'unique_values': self.df[col].nunique(),
                    'top_values': value_counts,
                    'missing_count': self.df[col].isnull().sum()
                }
            stats['categorical_summary'] = categorical_summary
        
        return stats