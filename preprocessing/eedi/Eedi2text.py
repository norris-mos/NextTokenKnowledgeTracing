import pandas as pd
import numpy as np
import json
import os
from tqdm import tqdm
import argparse
from multiprocessing import Pool
import functools


class EediToTextCustomT():

    """
    This class helps create sequences of text based histories for the EEDI dataset,
    aligned with the XES2textCustomTokens structure using custom tokens.

    Args:
        question_path: The csv file containing questions in the dataset
        answer_path: The csv file containing the students answers
        question_subject_path: The csv file with the question-subject relations
        misconception_path: The csv file containing all the misconceptions
    
    return:
        train_eedi_custom_data.jsonl
        test_eedi_custom_data.jsonl
    """

    def __init__(
        self,
        train_split: float = 0.9,
        random_seed: int = 42,
        max_sequence_length: int = 200,
        task: str = 'binary',
        concept=True,
        num_test_splits: int = 5,
        debug: bool = False,
        label_style: str = "bracket",
        history_fraction: float = 1.0,
    ):
        self.task = task
        self.user_ids = None
        self.concept = concept
        self.train_split = train_split
        self.random_seed = random_seed
        self.max_sequence_length = max_sequence_length
        self.filtered_users = set()  # Track users with sequences too long
        self.num_test_splits = num_test_splits
        self.debug = debug
        self.label_style = label_style.lower()
        if self.label_style not in {"bracket", "cr"}:
            raise ValueError("label_style must be either 'bracket' or 'cr'")
        if not (0 < history_fraction <= 1.0):
            raise ValueError("history_fraction must be between 0 (exclusive) and 1 (inclusive).")
        self.history_fraction = history_fraction
        
        # Create a string identifier for the filtering configuration
        self.filter_config_str = f"maxlen{max_sequence_length}"
        self.answers = None
        self.questions = None
        self.misconceptions = None
        self.question_subject = None
        self.merge = None
        self.train_users = None
        self.test_users = None
        self.num_questions = None
        self.num_quizzes = None
        self.prompt_preamble = "Given the following student's question and answer history:"
        self.prompt_target = "What do you predict they will answer for the target question:"

    def load_data(self, data_path: str, cold_start_questions: list = None) -> None:
        questions_path = os.path.join(data_path, 'questions.csv')
        answers_path = os.path.join(data_path, 'answer.csv')
        question_subject_path = os.path.join(data_path, 'question-subject.csv')
        misconception_path = os.path.join(data_path, 'misconception.csv')
        
        self.questions = pd.read_csv(questions_path)
        self.answers = pd.read_csv(answers_path)
        self.question_subject = pd.read_csv(question_subject_path)
        self.misconceptions = pd.read_csv(misconception_path)
        
        # Get unique user IDs
        self.user_ids = list(self.answers['UserId'].unique())
        
        # Clean and merge data
        self.answers = self.answers.drop('QuizSessionId', axis=1)
        self.merge = self.answers.merge(self.questions, on='QuestionId', how='left').dropna().reset_index(drop=True)
        
        # Merge with question-subject data to get SubjectName
        self.merge = self.merge.merge(self.question_subject, on='QuestionId', how='left')
        
        # Create mappings for question and quiz IDs
        self.merge['QuestionId_mapped'], self.question_uniques = pd.factorize(self.merge['QuestionId'])
        self.merge['QuizId_mapped'], self.quiz_uniques = pd.factorize(self.merge['QuizId'])
        
        # Shift to 1-based indexing
        self.merge['QuestionId_mapped'] += 1
        self.merge['QuizId_mapped'] += 1
        self.merge['QuestionId'] = self.merge['QuestionId_mapped']
        self.merge['QuizId'] = self.merge['QuizId_mapped']
        
        # Store dimensions for model configuration
        self.num_questions = len(self.question_uniques) + 1
        self.num_quizzes = len(self.quiz_uniques) + 1
        
        # Pre-group data by user for faster access
        self.user_groups = self.merge.groupby('UserId')
        
        # Cold start logic
        if cold_start_questions is not None:
            cold_start_users = set(self.merge[self.merge['QuestionId'].isin(cold_start_questions)]['UserId'].unique())
            all_users = set(self.user_ids)
            self.train_users = sorted(list(all_users - cold_start_users))
            self.test_users = sorted(list(cold_start_users))
            print(f"[Cold Start] Total users: {len(all_users)}")
            print(f"[Cold Start] Train users (never answered cold start questions): {len(self.train_users)}")
            print(f"[Cold Start] Test users (answered at least one cold start question): {len(self.test_users)}")
        else:
            # Standard random split
            np.random.seed(self.random_seed)
            shuffled_users = np.random.permutation(self.user_ids)
            split_idx = int(len(shuffled_users) * self.train_split)
            self.train_users = shuffled_users[:split_idx]
            self.test_users = shuffled_users[split_idx:]
            print(f"Successfully loaded EEDI data:")
            print(f"Total users: {len(self.user_ids)}")
            print(f"Train users: {len(self.train_users)} ({self.train_split*100:.1f}%)")
            print(f"Test users: {len(self.test_users)} ({(1-self.train_split)*100:.1f}%)")
        
        print(f"Number of unique questions: {self.num_questions}")
        print(f"Number of unique quizzes: {self.num_quizzes}")

    def format_history(self, interactions_df):
        """
        Format interaction history into a string representation using custom tokens
        matching the XES format structure.
        
        Args:
            interactions_df: DataFrame containing interaction history
            
        Returns:
            Formatted history string
        """
        history_items = []
        
        for _, row in interactions_df.iterrows():
            # Format question with <Q> tags
            item = f"<Q>: {str(row.QuestionText).replace('\n', ' ').replace('\r', '').strip()} "
            
            # Add options with <options> tags
            item += "<options>: "
            for option, text in [
                ('A', row.AnswerAText), 
                ('B', row.AnswerBText), 
                ('C', row.AnswerCText), 
                ('D', row.AnswerDText)
            ]:
                if text and isinstance(text, str) and text.strip():
                    item += f"{option}. {text.strip()} "
            item += "</options> "
            
            item += "</Q> "
            
            # Add knowledge component/construct with <KC> tags
            if self.concept:
                item += f"<KC> {row.ConstructName} </KC> "

            # Always include question identifier
            item += f"<QID> {row.QuestionId} </QID> "
            
            # Add correctness label using [CORRECT]/[INCORRECT] tokens
            truthy = row.IsCorrect is True or row.IsCorrect == "True" or str(row.IsCorrect).lower() == "true"
            if self.label_style == "bracket":
                correctness_label = "[CORRECT]" if truthy else "[INCORRECT]"
            else:
                correctness_label = "<cr> Correct </cr>" if truthy else "<cr> Incorrect </cr>"
            
            item += f"{correctness_label} "
            
            history_items.append(item)
        
        return " ".join(history_items)

    def create_train_sequences(self, train: str, save_path: str) -> None:
        """
        Create training sequences aligned with XES format.
        Creates one record per user with full history and final question as target.
        
        Args:
            train: "train" or "test" to specify which split to process
            save_path: Directory to save the output file
        """
        # Create output directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)
        
        # Select user set based on train/test
        if train == "train":
            users_to_process = self.train_users
        else:
            users_to_process = self.test_users
        
        # Debug mode: only process first few users
        if self.debug:
            users_to_process = users_to_process[:50]
            print(f"Debug mode: Processing only {len(users_to_process)} users")
        
        output_file = f'{save_path}/{train}_eedi_custom_data.jsonl'
        with open(output_file, "w", encoding="utf-8") as f:
            sequence_count = 0
            
            for user in tqdm(users_to_process, desc=f"Processing {train} sequences"):
                # Get user's interactions
                if user not in self.user_groups.groups:
                    continue
                
                user_interactions = self.user_groups.get_group(user)
                sorted_interactions = user_interactions.sort_values('DateAnswered').reset_index(drop=True)
                
                # Filter by sequence length
                if len(sorted_interactions) < 2 or len(sorted_interactions) > self.max_sequence_length:
                    continue
                
                # Use all interactions except the last as history
                history_interactions = sorted_interactions[:-1]
                if train == "train" and self.history_fraction < 1.0:
                    window_size = max(1, int(np.ceil(len(history_interactions) * self.history_fraction)))
                    history_interactions = history_interactions.iloc[-window_size:]
                target_interaction = sorted_interactions.iloc[-1]
                
                # Format history
                history = self.format_history(history_interactions)
                
                # Format target question
                target_question = str(target_interaction['QuestionText']).strip()
                
                # Format target options
                target_options = ""
                option_parts = []
                for opt_key, opt_text in [
                    ('A', target_interaction['AnswerAText']),
                    ('B', target_interaction['AnswerBText']),
                    ('C', target_interaction['AnswerCText']),
                    ('D', target_interaction['AnswerDText'])
                ]:
                    if opt_text and isinstance(opt_text, str) and opt_text.strip():
                        option_parts.append(f"{opt_key}. {opt_text.strip()}")
                target_options = " ".join(option_parts)
                
                # Format target knowledge component
                target_kc = ""
                if self.concept:
                    target_kc = f"<KC> {target_interaction['ConstructName']} </KC>"
                
                # Get correctness label for completion
                truthy_target = (
                    target_interaction['IsCorrect'] is True
                    or target_interaction['IsCorrect'] == "True"
                    or str(target_interaction['IsCorrect']).lower() == "true"
                )
                if self.label_style == "bracket":
                    correct_answer = "[CORRECT]" if truthy_target else "[INCORRECT]"
                else:
                    correct_answer = "<cr> Correct </cr>" if truthy_target else "<cr> Incorrect </cr>"
                
                # Create the record
                history_fraction_value = self.history_fraction if train == "train" else 1.0
                record = {
                    "prompt": f'{self.prompt_preamble} <history> {history} </history> {self.prompt_target} <target> <Q> {target_question} <options> {target_options} </options> {target_kc} </Q> </target>: ',
                    "completion": correct_answer,
                    "user": str(user),
                    "question_id": str(target_interaction['QuestionId']),
                    "sequence_position": -1,  # -1 indicates full sequence
                    "total_interactions": len(sorted_interactions),
                    "history_fraction": history_fraction_value,
                    "subject_name": str(target_interaction['SubjectName']) if pd.notna(target_interaction['SubjectName']) else "Unknown",
                    "construct": str(target_interaction['ConstructName']) if pd.notna(target_interaction['ConstructName']) else "Unknown"
                }
                
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                sequence_count += 1
            
            print(f"Created {sequence_count} {train} sequences")
            print(f"Output saved to: {output_file}")

    def create_test_sequences(self, save_path: str) -> None:
        """
        Create progressive test sequences aligned with XES format.
        Creates one record for each interaction point in each test user's history.
        
        Args:
            save_path: Directory to save the output file
        """
        # Create output directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)
        
        users_to_process = self.test_users
        
        # Debug mode: only process first few users
        if self.debug:
            users_to_process = users_to_process[:30]
            print(f"Debug mode: Processing only {len(users_to_process)} test users")
        
        output_file = f'{save_path}/test_eedi_custom_data.jsonl'
        with open(output_file, "w", encoding="utf-8") as f:
            sequence_count = 0
            
            for user in tqdm(users_to_process, desc="Processing test sequences"):
                # Get user's interactions
                if user not in self.user_groups.groups:
                    continue
                
                sorted_interactions = self.user_groups.get_group(user).sort_values('DateAnswered').reset_index(drop=True)
                
                # Filter by sequence length
                if len(sorted_interactions) < 2 or len(sorted_interactions) > self.max_sequence_length:
                    continue
                
                # Create progressive sequences - one for each interaction point
                for target_idx in range(1, len(sorted_interactions)):
                    # Use interactions 0 to target_idx-1 as history
                    history_interactions = sorted_interactions[:target_idx]
                    target_interaction = sorted_interactions.iloc[target_idx]
                    
                    # Format history
                    history = self.format_history(history_interactions)
                    
                    # Format target question
                    target_question = str(target_interaction['QuestionText']).strip()
                    
                    # Format target options
                    target_options = ""
                    option_parts = []
                    for opt_key, opt_text in [
                        ('A', target_interaction['AnswerAText']),
                        ('B', target_interaction['AnswerBText']),
                        ('C', target_interaction['AnswerCText']),
                        ('D', target_interaction['AnswerDText'])
                    ]:
                        if opt_text and isinstance(opt_text, str) and opt_text.strip():
                            option_parts.append(f"{opt_key}. {opt_text.strip()}")
                    target_options = " ".join(option_parts)
                    
                    # Format target knowledge component
                    target_kc = ""
                    if self.concept:
                        target_kc = f"<KC> {target_interaction['ConstructName']} </KC>"
                    
                    # Get correctness label for completion
                    truthy_target = (
                        target_interaction['IsCorrect'] is True
                        or target_interaction['IsCorrect'] == "True"
                        or str(target_interaction['IsCorrect']).lower() == "true"
                    )
                    if self.label_style == "bracket":
                        correct_answer = "[CORRECT]" if truthy_target else "[INCORRECT]"
                    else:
                        correct_answer = "<cr> Correct </cr>" if truthy_target else "<cr> Incorrect </cr>"
                    
                    # Calculate split ID for potential k-fold evaluation
                    split_id = sequence_count % self.num_test_splits
                    
                    # Create the record
                    record = {
                        "prompt": f'{self.prompt_preamble} <history> {history} </history> {self.prompt_target} <target> <Q> {target_question} <options> {target_options} </options> {target_kc} </Q> </target>: ',
                        "completion": correct_answer,
                        "user": str(user),
                        "question_id": str(target_interaction['QuestionId']),
                        "sequence_position": target_idx,
                        "total_interactions": len(sorted_interactions),
                        "subject_name": str(target_interaction['SubjectName']) if pd.notna(target_interaction['SubjectName']) else "Unknown",
                        "construct": str(target_interaction['ConstructName']) if pd.notna(target_interaction['ConstructName']) else "Unknown",
                        "split": split_id
                    }
                    
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    sequence_count += 1
            
            print(f"Created {sequence_count} test sequences")
            print(f"Output saved to: {output_file}")

    def calculate_dataset_statistics(self, save_path: str = None) -> dict:
        """
        Calculate and display comprehensive dataset statistics.
        
        Args:
            save_path: Optional path to save statistics as CSV file
            
        Returns:
            Dictionary containing all calculated statistics
        """
        import pandas as pd
        
        # Basic dataset statistics
        stats = {
            'Total Students': len(self.user_ids),
            'Total Interactions': len(self.merge),
            'Total Questions': len(self.question_uniques),
            'Total Quizzes': len(self.quiz_uniques)
        }
        
        # Calculate interactions per student
        interactions_per_student = self.merge.groupby('UserId').size()
        stats.update({
            'Avg Interactions per Student': round(interactions_per_student.mean(), 2),
            'Min Interactions per Student': interactions_per_student.min(),
            'Max Interactions per Student': interactions_per_student.max(),
            'Median Interactions per Student': interactions_per_student.median()
        })
        
        # Calculate accuracy statistics
        overall_accuracy = self.merge['IsCorrect'].mean()
        stats['Overall Accuracy'] = round(overall_accuracy, 4)
        
        # Print formatted statistics
        print("=" * 60)
        print("EEDI Dataset Statistics (Custom Tokens)")
        print("=" * 60)
        print(f"# of Students: {stats['Total Students']:,}")
        print(f"# of Interactions: {stats['Total Interactions']:,}")
        print(f"# of Questions: {stats['Total Questions']:,}")
        print(f"# of Quizzes: {stats['Total Quizzes']:,}")
        print()
        print("Interactions per Student:")
        print(f"  Average: {stats['Avg Interactions per Student']}")
        print(f"  Min: {stats['Min Interactions per Student']}")
        print(f"  Max: {stats['Max Interactions per Student']}")
        print(f"  Median: {stats['Median Interactions per Student']}")
        print()
        print(f"Overall Accuracy: {stats['Overall Accuracy']:.4f}")
        print()
        
        # Save to CSV if path provided
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            
            # Create summary dataframe
            summary_data = [
                ['Students', stats['Total Students']],
                ['Interactions', stats['Total Interactions']],
                ['Questions', stats['Total Questions']],
                ['Quizzes', stats['Total Quizzes']],
                ['Avg Interactions/Student', stats['Avg Interactions per Student']],
                ['Overall Accuracy', stats['Overall Accuracy']]
            ]
            
            summary_df = pd.DataFrame(summary_data, columns=['Metric', 'Value'])
            summary_df.to_csv(f"{save_path}/dataset_statistics_custom.csv", index=False)
            
            print(f"\nStatistics saved to {save_path}/")
        
        return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create EEDI dataset with custom tokens (aligned with XES format)")
    parser.add_argument("--input", type=str, help="Path to the eedi files", required=True)
    parser.add_argument("--output", type=str, help="Path to the output files", required=True)
    parser.add_argument("--max_sequence_length", type=int, default=200, help="Maximum sequence length")
    parser.add_argument("--task", type=str, default="binary", required=True)
    parser.add_argument("--train_split", type=float, default=0.9, help="Train split ratio")
    parser.add_argument("--cold_start_file", type=str, default=None, help="Path to cold start questions JSON file (optional)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--debug", action="store_true", help="Debug mode - process only a few users")
    parser.add_argument("--num_test_splits", type=int, default=5, help="Number of test splits for k-fold evaluation")
    parser.add_argument(
        "--label_style",
        type=str,
        choices=["bracket", "cr"],
        default="bracket",
        help="Choose correctness label style: '[CORRECT]/[INCORRECT]' (bracket) or '<cr> Correct </cr>' (cr).",
    )
    parser.add_argument(
        "--history_fraction",
        type=float,
        default=1.0,
        help="Fraction of the historical context to keep for training (0-1]."
    )
    args = parser.parse_args()

    # Initialize the data processor
    data = EediToTextCustomT(
        train_split=args.train_split,
        random_seed=args.seed,
        max_sequence_length=args.max_sequence_length,
        task=args.task,
        debug=args.debug,
        num_test_splits=args.num_test_splits,
        label_style=args.label_style,
        history_fraction=args.history_fraction,
    )

    # Load cold start questions only if explicitly provided
    cold_start_questions = None
    if args.cold_start_file:
        print(f"Using cold start file: {args.cold_start_file}")
        with open(args.cold_start_file, 'r') as f:
            cold_start_data = json.load(f)
            cold_start_questions = cold_start_data.get('question_ids', [])
        print(f"Loaded {len(cold_start_questions)} cold start questions")
    else:
        print("No cold start file provided - using standard random train/test split")
    
    # Load the data
    data.load_data(args.input, cold_start_questions=cold_start_questions)

    # Calculate and save statistics
    statistics = data.calculate_dataset_statistics(save_path=args.output)

    # Create sequences
    print("\nCreating training sequences...")
    data.create_train_sequences(train="train", save_path=args.output)
    data.create_train_sequences(train="test", save_path=args.output)
    
    print("\nCreating test sequences...")
    #data.create_test_sequences(save_path=args.output)
    
    print("\n✅ Dataset creation complete!")
