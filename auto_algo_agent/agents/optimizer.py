from typing import Dict, List

from auto_algo_agent.actions.action_library import ACTION_LIBRARY


class Optimizer:
    def choose_actions(self, reflection: Dict) -> List[str]:
        actions: List[str] = []
        for diag in reflection.get("diagnosis", []):
            actions.extend(ACTION_LIBRARY.get(diag, []))

        actions.extend(reflection.get("next_actions", []))

        dedup = []
        for action in actions:
            if action not in dedup:
                dedup.append(action)
        return dedup[:3]
