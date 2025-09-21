"""
Conservative NLP Module - Smart synonym matching with minimal, obvious mappings
Only tries very close synonyms if initial search returns empty results
Never gives misleading fallbacks - respects true zero results
"""

import pandas as pd
from typing import Dict, List, Tuple, Optional


class ConservativeNLP:
    """Conservative synonym matching that only tries obvious, close alternatives"""

    def __init__(self):
        # Minimal synonym dictionary - only obvious, very close matches
        self.synonyms = {
            # Alcohol-related
            'dui': 'alcohol',
            'drunk': 'alcohol',
            'intoxicated': 'alcohol',
            'impaired': 'alcohol',

            # Distraction-related
            'texting': 'distracted',
            'phone': 'distracted',
            'cell': 'distracted',
            'mobile': 'distracted',

            # Speed-related
            'racing': 'speed',
            'fast': 'speed',
            'excessive': 'speed',

            # Vehicle types
            'bike': 'bicycle',
            'car': 'vehicle',
            'auto': 'vehicle',
            'automobile': 'vehicle',

            # Weather-related
            'wet': 'rain',
            'slippery': 'rain',
            'icy': 'snow',
            'winter': 'snow',

            # Direction/location
            'intersection': 'cross',
            'highway': 'road',
            'street': 'road',
            'avenue': 'road'
        }

    def smart_column_search(self, user_term: str, df: pd.DataFrame,
                           target_columns: List[str]) -> Tuple[pd.DataFrame, str]:
        """
        Smart search that tries original term, then one close synonym if needed

        Returns:
            - Filtered dataframe
            - Explanation message of what was found/searched
        """
        user_term_lower = user_term.lower().strip()

        # Validate that target columns exist
        valid_columns = [col for col in target_columns if col in df.columns]
        if not valid_columns:
            return df.iloc[0:0], f"Cannot search for '{user_term}' - no relevant columns found in dataset"

        # Step 1: Try exact user term
        filtered_df = self._search_in_columns(user_term_lower, df, valid_columns)
        if len(filtered_df) > 0:
            return filtered_df, f"Found {len(filtered_df):,} records containing '{user_term}'"

        # Step 2: Try one close synonym if available
        synonym = self.synonyms.get(user_term_lower)
        if synonym:
            synonym_df = self._search_in_columns(synonym, df, valid_columns)
            if len(synonym_df) > 0:
                return synonym_df, f"Found {len(synonym_df):,} records containing '{synonym}' (searched for '{user_term}')"

        # Step 3: True zero - explain what was searched
        searched_terms = [user_term_lower]
        if synonym:
            searched_terms.append(synonym)

        search_desc = "', '".join(searched_terms)
        return df.iloc[0:0], f"No records found containing '{search_desc}' in available data"

    def _search_in_columns(self, term: str, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Search for term across specified columns"""
        if not columns:
            return df.iloc[0:0]

        # Create combined mask across all target columns
        combined_mask = pd.Series([False] * len(df), index=df.index)

        for col in columns:
            if col in df.columns:
                # Case-insensitive contains search
                col_mask = df[col].astype(str).str.lower().str.contains(
                    term, case=False, na=False, regex=False
                )
                combined_mask |= col_mask

        return df[combined_mask]

    def extract_search_terms(self, query: str) -> List[str]:
        """Extract potential search terms from natural language query"""
        # Remove common stop words and question words
        stop_words = {
            'how', 'many', 'what', 'where', 'when', 'who', 'why',
            'show', 'me', 'the', 'and', 'or', 'in', 'on', 'at', 'by',
            'from', 'with', 'involving', 'due', 'to', 'caused', 'crashes',
            'accidents', 'incidents', 'records', 'data', 'rows'
        }

        # Split query into words and filter
        words = query.lower().split()
        terms = [word.strip('.,!?') for word in words if word not in stop_words and len(word) > 2]

        return terms

    def get_relevant_columns(self, df: pd.DataFrame, search_context: str = None) -> List[str]:
        """Get columns that are likely relevant for text search"""
        text_columns = []

        # Get all text/object columns
        for col in df.columns:
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                text_columns.append(col)

        # If search context provided, prioritize relevant columns
        if search_context:
            context_lower = search_context.lower()
            prioritized = []

            # Prioritize columns based on context keywords
            for col in text_columns:
                col_lower = col.lower()
                if any(keyword in col_lower for keyword in ['factor', 'cause', 'reason', 'type']):
                    if any(ctx in context_lower for ctx in ['dui', 'alcohol', 'speed', 'distract']):
                        prioritized.append(col)
                elif any(keyword in col_lower for keyword in ['vehicle', 'type', 'model']):
                    if any(ctx in context_lower for ctx in ['car', 'truck', 'bike', 'vehicle']):
                        prioritized.append(col)
                elif any(keyword in col_lower for keyword in ['location', 'street', 'road', 'place']):
                    if any(ctx in context_lower for ctx in ['street', 'road', 'highway', 'location']):
                        prioritized.append(col)

            # Add remaining text columns
            for col in text_columns:
                if col not in prioritized:
                    prioritized.append(col)

            return prioritized

        return text_columns

    def smart_filter_explanation(self, query: str, df: pd.DataFrame,
                                applied_filters: List[str]) -> str:
        """Generate clear explanation of what filters were applied and results"""
        total_original = len(df)

        if not applied_filters:
            return f"No filters applied - showing all {total_original:,} records"

        filter_desc = ", ".join(applied_filters)
        return f"Applied filters: {filter_desc}"