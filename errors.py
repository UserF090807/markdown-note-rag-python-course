class NoteRagError(Exception):
    """所有可向用户解释的项目异常。"""


class InputError(NoteRagError):
    pass


class NotesFileError(NoteRagError):
    pass


class IndexDataError(NoteRagError):
    pass


class LLMServiceError(NoteRagError):
    pass


class LLMTimeoutError(NoteRagError):
    pass


class LLMResponseError(NoteRagError):
    pass
