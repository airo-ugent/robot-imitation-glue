import shutil
from pathlib import Path
from typing import Callable, Dict, Optional

import tqdm
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def _remove_existing_output(root_dir: Path, new_root_dir: Path, verbose: bool) -> None:
    """remove a previous dataset in new_root_dir, refuses to remove the original dataset or anything else."""
    source, output = root_dir.resolve(), new_root_dir.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError(f"new_root_dir {new_root_dir} overlaps with the original dataset {root_dir}.")
    if not new_root_dir.exists():
        return
    if any(new_root_dir.iterdir()) and not (new_root_dir / "meta" / "info.json").exists():
        raise ValueError(f"{new_root_dir} exists but is not a LeRobot dataset, not removing it.")
    if verbose:
        print(f"Removing existing directory: {new_root_dir}")
    shutil.rmtree(new_root_dir)


def transform_dataset(  # noqa: C901
    repo_id: Optional[str] = None,
    root_dir: Optional[str] = None,
    new_root_dir: str = None,
    new_repo_id: Optional[str] = None,
    transform_fn: Callable[[Dict], Dict] = None,
    transform_features_fn: Optional[Callable[[Dict], Dict]] = None,
    features_to_drop: Optional[list] = None,
    episodes_to_drop: Optional[list] = None,
    use_videos: bool = True,
    image_writer_processes: int = 0,
    image_writer_threads: int = 16,
    verbose: bool = True,
) -> LeRobotDataset:
    """Transform a LeRobot dataset using custom mapping functions.

    This function creates a new LeRobot dataset by applying transformation functions
    to both the dataset features and each frame in the original dataset.
    The original dataset remains unchanged. An existing dataset in new_root_dir is replaced.

    Args:
        repo_id: Repository ID for the original dataset. Either repo_id or root_dir must be provided.
        root_dir: Path to the original LeRobot dataset. Either repo_id or root_dir must be provided.
        new_root_dir: Path to save the transformed LeRobot dataset.
        new_repo_id: Repository ID for the new dataset (defaults to original repo_id + '_transformed').
        transform_fn: Function that takes a frame dictionary and returns a transformed frame dictionary. The frame
            holds the 'task' string, which lerobot requires in every frame, so keep it in the returned frame. It
            also holds the int 'episode_index' and 'frame_index' of the source frame, for transforms that need the
            episode context; they are removed from the returned frame (the new dataset numbers its own frames).
            Return None to drop the frame; an episode without any remaining frame is dropped.
        transform_features_fn: Optional function that takes a features dictionary and returns a transformed features dictionary.
        features_to_drop: List of feature names to drop from the new dataset.
        use_videos: Whether to use videos for the new dataset.
        image_writer_processes: Number of processes for image writing.
        image_writer_threads: Number of threads for image writing.
        verbose: Whether to print progress information.

    Returns:
        The transformed LeRobot dataset.

    Raises:
        ValueError: If neither repo_id nor root_dir is provided, if new_root_dir overlaps with the original dataset,
            or if new_root_dir exists but is not a LeRobot dataset.
    """
    if repo_id is None and root_dir is None:
        raise ValueError("Either repo_id or root_dir must be provided.")

    if transform_fn is None:
        raise ValueError("transform_fn must be provided.")

    # Set default new repo ID if not provided
    if new_repo_id is None and repo_id is not None:
        new_repo_id = f"{repo_id}_transformed"

    if verbose:
        print(f"Transforming dataset from {root_dir or repo_id} to {new_root_dir}")
        if features_to_drop:
            print(f"Features to drop: {features_to_drop}")

    # Load the original dataset
    if verbose:
        print(f"Loading dataset from {root_dir or repo_id}")

    dataset = LeRobotDataset(repo_id=repo_id, root=root_dir)
    if episodes_to_drop:
        n_episodes = dataset.meta.total_episodes
        episodes_to_include = sorted(set(range(n_episodes)).difference(episodes_to_drop))
        print(f"dropping specified episodes, episodes to include = {episodes_to_include}")
        dataset = LeRobotDataset(repo_id=repo_id, root=root_dir, episodes=episodes_to_include)

    # only after the original dataset was loaded, so that a wrong path does not cost the previous output
    _remove_existing_output(Path(dataset.root), Path(new_root_dir), verbose)

    # Get the original features
    old_features = dataset.features

    # Create new features dictionary
    new_features = {}
    for key, value in old_features.items():
        if features_to_drop and key in features_to_drop:
            continue
        new_features[key] = value

    # Apply feature transformation if provided
    if transform_features_fn is not None:
        new_features = transform_features_fn(new_features)

    # Create a new empty dataset
    if verbose:
        print(f"Creating new dataset at {new_root_dir}")

    new_dataset = LeRobotDataset.create(
        repo_id=new_repo_id,
        fps=dataset.fps,
        root=new_root_dir,
        features=new_features,
        use_videos=use_videos,
        image_writer_processes=image_writer_processes,
        image_writer_threads=image_writer_threads,
    )

    # Process the frames of the (selected) episodes in order, saving an episode whenever the source episode changes.
    # dataset[i] indexes the selected frames only, so this does not need the absolute frame indices of the episodes.
    if verbose:
        print(f"Processing {dataset.num_episodes} episodes")

    current_episode = None
    n_frames_in_episode = 0
    for idx in tqdm.tqdm(range(len(dataset)), disable=not verbose):
        frame = dataset[idx]
        episode_index = int(frame["episode_index"])
        frame_index = int(frame["frame_index"])
        if current_episode is not None and episode_index != current_episode and n_frames_in_episode > 0:
            new_dataset.save_episode()
            n_frames_in_episode = 0
        current_episode = episode_index

        # these are auto-generated, so remove them from the frame
        features_to_drop_list = ["index", "timestamp", "frame_index", "episode_index", "task_index"]
        if features_to_drop:
            features_to_drop_list.extend(features_to_drop)
        frame = {k: v for k, v in frame.items() if k not in features_to_drop_list}

        for key, value in frame.items():
            # drop auto-generated meta data
            # convert 0D tensors to 1D tensors
            if hasattr(value, "shape") and len(value.shape) == 0:
                value = value.unsqueeze(0)
                frame[key] = value
            # make images channel-last again
            if hasattr(value, "shape") and len(value.shape) == 3:
                value = value.permute(1, 2, 0)
                frame[key] = value

        # Apply the transformation function
        frame["episode_index"] = episode_index
        frame["frame_index"] = frame_index
        new_frame = transform_fn(frame)
        if new_frame is None:
            continue
        new_frame = {k: v for k, v in new_frame.items() if k not in ("episode_index", "frame_index")}

        # Add the transformed frame to the new dataset
        new_dataset.add_frame(new_frame)
        n_frames_in_episode += 1

    if n_frames_in_episode > 0:
        new_dataset.save_episode()
    # flushes and closes the parquet writers, the new dataset is not readable before this
    new_dataset.finalize()

    if verbose:
        print(f"Dataset transformation complete. New dataset saved at {new_root_dir}")

    return new_dataset


# Example usage:
if __name__ == "__main__":  # noqa: C901
    from robot_imitation_glue.preprocessing import ORIGINAL_IMAGE_KEYS, remap_to_lerobot_keys

    # Example mapping, the shared key mapping is used for the observation keys.
    example_key_mapping = {
        "scene_image": "observation.images.scene_image",
        "wrist_image": "observation.images.wrist_image",
        "joints": "observation.joints",
        "gripper_state": "observation.gripper_state",
    }

    # Example transformation function that renames features, works both on frames and on the features dict.
    def example_transform(frame):
        return remap_to_lerobot_keys(frame, example_key_mapping)

    # Example call
    transform_dataset(
        root_dir="datasets/pick-cube-val",
        new_root_dir="datasets/pick_cube-transformed-test",
        transform_fn=example_transform,
        transform_features_fn=example_transform,
        features_to_drop=ORIGINAL_IMAGE_KEYS,
    )
