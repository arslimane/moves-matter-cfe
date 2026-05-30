import os
import warnings
import logging
import pandas as pd
from typing import Optional, Dict, List, Tuple
import time
from PPO_train_custom import Config, train_ppo_for_counterfactuals, generate_counterfactuals
from utils import get_metrics

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


def run_ppo_and_metrics(use_custom_policy: bool = True, compare_both: bool = False):
    """Run PPO counterfactual generation on multiple datasets and calculate metrics."""
    # Define dataset and model pairs
    datasets = [
        {
            'dataset_name': 'breast_cancer',
            'dataset_path': 'data/breast_cancer.csv',
            'model_path': 'classification_models/breast_cancer_model.pt',
            'constraints': {},
            'indices_to_use': Config.INDICES_TO_USE
        },
        {
            'dataset_name': 'diabetes',
            'dataset_path': 'data/diabetes.csv',
            'model_path': 'classification_models/diabetes_model.pt',
            'constraints': {},
            'indices_to_use': Config.INDICES_TO_USE
        },
        {
            'dataset_name': 'adult',
            'dataset_path': 'data/adult.csv',
            'model_path': 'classification_models/adult_model.pt',
            'constraints': {},
            'indices_to_use': Config.INDICES_TO_USE
        },
        {
            'dataset_name': 'bank',
            'dataset_path': 'data/bank.csv',
            'model_path': 'classification_models/bank_model.pt',
            'constraints': {},
            'indices_to_use': Config.INDICES_TO_USE
        }
    ]
    
    # Determine which policies to run
    if compare_both:
        policies_to_run = [
            {'use_custom': False, 'name': 'Standard MLP'},
            {'use_custom': True, 'name': 'Custom Counterfactual'}
        ]
    else:
        policies_to_run = [
            {'use_custom': use_custom_policy, 
             'name': 'Custom Counterfactual' if use_custom_policy else 'Standard MLP'}
        ]
    
    all_results = {}
    
    # Run for each policy type
    for policy_config in policies_to_run:
        use_custom = policy_config['use_custom']
        policy_name = policy_config['name']
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Running with {policy_name} Policy")
        logger.info(f"{'='*80}\n")
        
        results = []
        
        # Process each dataset
        for dataset in datasets:
            dataset_name = dataset['dataset_name']
            dataset_path = dataset['dataset_path']
            model_path = dataset['model_path']
            constraints = dataset['constraints']
            indices_to_use = dataset['indices_to_use']
            
            # Add policy suffix to save path
            policy_suffix = "_custom" if use_custom else "_standard"
            save_path = os.path.join(
                Config.DATA_DIR, 
                f"generated_counterfactuals_ppo_{dataset_name}{policy_suffix}.csv"
            )
            
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing dataset: {dataset_name} with {policy_name} policy")
            logger.info(f"{'='*60}")
            
            # Validate dataset and model existence
            if not os.path.exists(dataset_path):
                logger.error(f"Dataset file {dataset_path} not found. Skipping.")
                results.append({
                    'dataset_name': dataset_name,
                    'policy': policy_name,
                    'error': f"Dataset file {dataset_path} not found"
                })
                continue
            
            if not os.path.exists(model_path):
                logger.warning(f"Model file {model_path} not found. Will train a new one.")
            
            # Train or load PPO model
            try:
                logger.info(f"Training/Loading PPO model with {policy_name} policy...")
                ppo_model, env = train_ppo_for_counterfactuals(
                    dataset_path=dataset_path,
                    model_path=model_path,
                    logs_dir=Config.LOGS_DIR,
                    save_dir=Config.SAVE_DIR,
                    total_timesteps=Config.TOTAL_TIMESTEPS,
                    mode=Config.TRAINING_MODE,
                    constraints=constraints,
                    verbose=1,
                    use_custom_policy=use_custom  # Pass the policy flag
                )
                logger.info(f"✓ PPO model ready for {dataset_name}")
            except Exception as e:
                logger.error(f"✗ Failed to process PPO model for {dataset_name}: {e}")
                results.append({
                    'dataset_name': dataset_name,
                    'policy': policy_name,
                    'error': f"Failed to process PPO model: {e}"
                })
                continue
            
            # Generate counterfactuals and measure time
            try:
                logger.info(f"Generating counterfactuals for {dataset_name}...")
                start_time = time.time()
                counterfactuals, original_df, counterfactual_df = generate_counterfactuals(
                    ppo_model=ppo_model,
                    env=env,
                    dataset_path=dataset_path,
                    save_path=save_path,
                    specific_indices=indices_to_use,
                    max_steps_per_sample=Config.MAX_STEPS_PER_SAMPLE,
                    use_mcts=False,
                    mcts_simulations=Config.MCTS_SIMULATIONS,
                    verbose=1
                )
                generation_time = time.time() - start_time
                logger.info(f"✓ Counterfactuals saved to {save_path}")
                logger.info(f"  Generation time: {generation_time:.2f} seconds")
            except Exception as e:
                logger.error(f"✗ Failed to generate counterfactuals for {dataset_name}: {e}")
                results.append({
                    'dataset_name': dataset_name,
                    'policy': policy_name,
                    'error': f"Failed to generate counterfactuals: {e}"
                })
                continue
            
            # Calculate metrics
            original_csv = f"{os.path.splitext(save_path)[0]}_original.csv"
            try:
                logger.info(f"Calculating metrics for {dataset_name}...")
                coverage, distance, implausibility, sparsity, actionability, diversity = get_metrics(
                    original_csv_path=original_csv,
                    counterfactual_csv_path=save_path,
                    constraints=constraints
                )
                
                # Calculate success metrics
                success_count = sum(1 for cf in counterfactuals if cf.get('success', False))
                total_count = len(counterfactuals)
                
                results.append({
                    'dataset_name': dataset_name,
                    'policy': policy_name,
                    'coverage': coverage,
                    'distance': distance,
                    'implausibility': implausibility,
                    'sparsity': sparsity,
                    'actionability': actionability,
                    'diversity': diversity,
                    'generation_time_seconds': generation_time,
                    'success_count': success_count,
                    'total_count': total_count,
                    'success_rate': success_count / total_count if total_count > 0 else 0
                })
                logger.info(f"✓ Metrics calculated for {dataset_name}")
            except Exception as e:
                logger.error(f"✗ Failed to calculate metrics for {dataset_name}: {e}")
                results.append({
                    'dataset_name': dataset_name,
                    'policy': policy_name,
                    'error': f"Failed to calculate metrics: {e}"
                })
        
        all_results[policy_name] = results
    
    # Log results
    if compare_both:
        log_comparison_results(all_results)
    else:
        log_single_results(all_results[policies_to_run[0]['name']])
    
    # Save results to CSV
    save_results_to_csv(all_results, compare_both)
    
    return all_results


def log_single_results(results: List[Dict]):
    """Log results for a single policy."""
    logger.info(f"\n{'='*80}")
    logger.info("FINAL RESULTS")
    logger.info(f"{'='*80}\n")
    
    for result in results:
        logger.info(f"\n{'-'*60}")
        logger.info(f"Dataset: {result['dataset_name']}")
        logger.info(f"{'-'*60}")
        
        if 'error' in result:
            logger.info(f"Error: {result['error']}")
        else:
            logger.info(f"✓ Coverage:        {result['coverage']:.2%} ({result['success_count']}/{result['total_count']})")
            logger.info(f"  Distance:        {result['distance']:.4f}")
            logger.info(f"  Sparsity:        {result['sparsity']:.4f} features changed")
            logger.info(f"  Implausibility:  {result['implausibility']:.4f}")
            logger.info(f"  Actionability:   {result['actionability']:.2%}")
            logger.info(f"  Diversity:       {result['diversity']:.4f}")
            logger.info(f"  Generation time: {result['generation_time_seconds']:.2f}s")


def log_comparison_results(all_results: Dict[str, List[Dict]]):
    """Log comparison results between policies."""
    logger.info(f"\n{'='*100}")
    logger.info("COMPARISON RESULTS: Standard MLP vs Custom Counterfactual Policy")
    logger.info(f"{'='*100}\n")
    
    # Get dataset names
    dataset_names = [r['dataset_name'] for r in all_results['Standard MLP'] if 'error' not in r]
    
    for dataset_name in dataset_names:
        logger.info(f"\n{'-'*100}")
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"{'-'*100}")
        
        # Find results for both policies
        standard_result = next((r for r in all_results['Standard MLP'] if r['dataset_name'] == dataset_name), None)
        custom_result = next((r for r in all_results['Custom Counterfactual'] if r['dataset_name'] == dataset_name), None)
        
        if not standard_result or not custom_result or 'error' in standard_result or 'error' in custom_result:
            logger.info("Incomplete results for comparison")
            continue
        
        # Calculate improvements
        coverage_diff = custom_result['coverage'] - standard_result['coverage']
        distance_diff = ((standard_result['distance'] - custom_result['distance']) / standard_result['distance'] * 100) if standard_result['distance'] > 0 else 0
        sparsity_diff = ((standard_result['sparsity'] - custom_result['sparsity']) / standard_result['sparsity'] * 100) if standard_result['sparsity'] > 0 else 0
        time_diff = ((standard_result['generation_time_seconds'] - custom_result['generation_time_seconds']) / standard_result['generation_time_seconds'] * 100) if standard_result['generation_time_seconds'] > 0 else 0
        
        logger.info(f"\n{'Metric':<20} {'Standard':<15} {'Custom':<15} {'Improvement':<20}")
        logger.info(f"{'-'*70}")
        logger.info(f"{'Coverage':<20} {standard_result['coverage']:<15.2%} {custom_result['coverage']:<15.2%} {coverage_diff:>+.2%}")
        logger.info(f"{'Distance':<20} {standard_result['distance']:<15.4f} {custom_result['distance']:<15.4f} {distance_diff:>+.1f}%")
        logger.info(f"{'Sparsity':<20} {standard_result['sparsity']:<15.4f} {custom_result['sparsity']:<15.4f} {sparsity_diff:>+.1f}%")
        logger.info(f"{'Implausibility':<20} {standard_result['implausibility']:<15.4f} {custom_result['implausibility']:<15.4f}")
        logger.info(f"{'Actionability':<20} {standard_result['actionability']:<15.2%} {custom_result['actionability']:<15.2%}")
        logger.info(f"{'Diversity':<20} {standard_result['diversity']:<15.4f} {custom_result['diversity']:<15.4f}")
        logger.info(f"{'Time (seconds)':<20} {standard_result['generation_time_seconds']:<15.2f} {custom_result['generation_time_seconds']:<15.2f} {time_diff:>+.1f}%")
        
        # Highlight key improvements
        logger.info(f"\n{'Key Improvements with Custom Policy:':^70}")
        if sparsity_diff > 0:
            logger.info(f"  ✓ {sparsity_diff:.1f}% fewer features changed (better sparsity)")
        if distance_diff > 0:
            logger.info(f"  ✓ {distance_diff:.1f}% smaller distance (closer to original)")
        if coverage_diff > 0:
            logger.info(f"  ✓ {coverage_diff:.1%} better coverage")
        if time_diff > 0:
            logger.info(f"  ✓ {time_diff:.1f}% faster generation")


def _save_per_method(policy_name: str, results: List[Dict]) -> None:
    # write data/ppo_{standard|custom}_results.csv for compute_composite
    rows = []
    for r in results:
        if "error" in r:
            continue
        rows.append({
            "dataset": r["dataset_name"],
            "coverage": round(r["coverage"] * 100, 2),  # store as %
            "distance": round(r["distance"], 4),
            "sparsity": round(r["sparsity"], 4),
            "implausibility": round(r["implausibility"], 4),
            "actionability": round(r["actionability"], 4),
            "diversity": round(r["diversity"], 4),
            "gen_time_seconds": round(r["generation_time_seconds"], 2),
        })
    suffix = "custom" if "Custom" in policy_name else "standard"
    path = os.path.join(Config.DATA_DIR, f"ppo_{suffix}_results.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info("Per-method results saved -> %s", path)


def save_results_to_csv(all_results: Dict[str, List[Dict]], compare_both: bool):
    """Save results to CSV files."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # per-method CSVs (used by compute_composite.py)
    for policy_name, results in all_results.items():
        _save_per_method(policy_name, results)
    
    if compare_both:
        # Create comparison DataFrame
        comparison_data = []
        
        for policy_name, results in all_results.items():
            for result in results:
                if 'error' not in result:
                    row = {
                        'policy': policy_name,
                        'dataset': result['dataset_name'],
                        'coverage': result['coverage'],
                        'distance': result['distance'],
                        'sparsity': result['sparsity'],
                        'implausibility': result['implausibility'],
                        'actionability': result['actionability'],
                        'diversity': result['diversity'],
                        'generation_time': result['generation_time_seconds'],
                        'success_count': result['success_count'],
                        'total_count': result['total_count']
                    }
                    comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        csv_path = os.path.join(Config.DATA_DIR, f"policy_comparison_{timestamp}.csv")
        df.to_csv(csv_path, index=False)
        logger.info(f"\n✓ Comparison results saved to {csv_path}")
        
        # Create summary table
        summary = df.pivot_table(
            index='dataset',
            columns='policy',
            values=['coverage', 'distance', 'sparsity', 'generation_time']
        )
        summary_path = os.path.join(Config.DATA_DIR, f"policy_comparison_summary_{timestamp}.csv")
        summary.to_csv(summary_path)
        logger.info(f"✓ Summary table saved to {summary_path}")
    else:
        # Save single policy results
        policy_name = list(all_results.keys())[0]
        results = all_results[policy_name]
        
        data = []
        for result in results:
            if 'error' not in result:
                data.append({
                    'dataset': result['dataset_name'],
                    'coverage': result['coverage'],
                    'distance': result['distance'],
                    'sparsity': result['sparsity'],
                    'implausibility': result['implausibility'],
                    'actionability': result['actionability'],
                    'diversity': result['diversity'],
                    'generation_time': result['generation_time_seconds']
                })
        
        df = pd.DataFrame(data)
        policy_suffix = "custom" if "Custom" in policy_name else "standard"
        csv_path = os.path.join(Config.DATA_DIR, f"results_{policy_suffix}_{timestamp}.csv")
        df.to_csv(csv_path, index=False)
        logger.info(f"\n✓ Results saved to {csv_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run PPO counterfactual generation benchmarks')
    parser.add_argument(
        '--policy',
        type=str,
        choices=['standard', 'custom', 'both'],
        default='custom',
        help='Which policy to use: standard (MlpPolicy), custom (CounterfactualPolicy), or both (compare)'
    )
    
    args = parser.parse_args()
    
    if args.policy == 'both':
        logger.info("Running comparison between Standard and Custom policies")
        results = run_ppo_and_metrics(use_custom_policy=False, compare_both=True)
    elif args.policy == 'custom':
        logger.info("Running with Custom CounterfactualPolicy")
        results = run_ppo_and_metrics(use_custom_policy=True, compare_both=False)
    else:  # standard
        logger.info("Running with Standard MlpPolicy")
        results = run_ppo_and_metrics(use_custom_policy=False, compare_both=False)