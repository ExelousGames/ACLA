import {
    InvalidOperationCallError,
    OperationExecutionError,
    OperationNotRegisteredError,
    createOperationFrom,
    asTool,
    asWorkflow,
    type Tool,
    type Workflow,
    type Operation,
    type OperationExecutionOutput,
    type OperationNormalOutput,
    type OperationStatusPayload,
} from './operation-base';
import {
    OPERATION_COMPONENT_NAMES,
    ComponentRefUnavailableError,
    resolveNamedComponentHandle,
    type OperationComponentRefDirectory,
} from 'contexts/OperationComponentRefContext';
import type {
    WorkflowDispatcher,
    OperationKind,
    WorkflowPanelHandle,
    LiveRangeTodoListHandle,
    ProcedurePlanHandle,
    OperationQueryResult,
} from 'components/ai-operations';
import type { LiveSessionHandle } from 'views/live-session/LiveSessionView';
import type {
    AnalysisResultOverlayResult,
    AnalysisResultsChartHandle,
} from 'views/session-shared/visualization/charts/AnalysisResultsChart';
import type {
    ApplyAnalysisResultQueryInput,
    QueryLapAnalysisResultInput,
    QueryLapAnalysisResultOutput,
} from 'views/session-shared/visualization/charts/analysisResultsQuery';
import { getSingletonVisualizationComponentName } from 'views/session-shared/visualization/visualization-component-names';
import type { QueryResult, QueryScope } from 'views/session-shared/session-intelligence/types';
import type { DesktopGame } from 'contexts/DesktopGameContext';
import type { AppendProcedurePlanInput } from 'components/ai-operations/ProcedurePlan';
import type { AppendRepeatablePlanInput } from 'components/ai-operations/RepeatablePlan';
import type { CreateLiveRangeTodoListInput } from 'views/live-session/ai-operations/live-range-todo-list-types';
import { WorkflowComponentBase } from 'components/ai-operations/WorkflowComponentBase';
import { readToolCall, type ToolCall } from 'components/ai-operations/tool';
import { readWorkflowCall, type WorkflowCall } from 'components/ai-operations/workflow';
import type {
    ProcedurePlanInput,
    RepeatablePlanInput,
    LiveRangeTodoListInput,
} from 'components/ai-operations';

export type {
    ApplyAnalysisResultQueryInput,
    ApplyAnalysisResultQueryOutput,
    QueryLapAnalysisResultInput,
    QueryLapAnalysisResultOutput,
} from 'views/session-shared/visualization/charts/analysisResultsQuery';

// The assistant protocol also supports optional tools from the Analyst dashboard.
interface SessionAnalysisHandle {
    runRecordedAnalysisForAi(args: Record<string, unknown>): Operation<OperationNormalOutput>;
    getRecordedAnalysisForAi(args: Record<string, unknown>): Operation<OperationNormalOutput>;
    getRecordedSessionContextForAi(args: Record<string, unknown>): Operation<OperationNormalOutput>;
    analyzeTelemetryForAi(args: Record<string, unknown>): Operation<OperationNormalOutput>;
}

interface UserSummaryHandle {
    getUserSummaryMapLevel(args: Record<string, unknown>): Operation<OperationNormalOutput>;
    getAvailableUserSummaryMaps(): Operation<OperationNormalOutput>;
    searchUserSummaryMapLevel(args: Record<string, unknown>): Operation<OperationNormalOutput>;
}

export interface FrontendAiCommandContext {
    workflowCaller?: WorkflowComponentBase<any>;
    componentRefs?: OperationComponentRefDirectory;
    sessionId?: string;
    sessionMode?: 'front_desk' | 'live' | 'recorded' | 'user_summary';
    sessionGame?: DesktopGame | null;
}

export interface DisplaySpecificResultInOverlayArguments {
    page_id: string;
    result_id: string;
}

export type DisplaySpecificResultInOverlayResult = AnalysisResultOverlayResult;

export type FrontendOperationName = typeof definitionList[number]['name'];
export type FrontendAiQueryName = Extract<FrontendOperationName, `query_${string}`>;

export type TelemetryMetricReduce = 'avg' | 'min' | 'max' | 'stats';

export type QueryTelemetryMetricArguments<
    TReduce extends TelemetryMetricReduce,
> = {
    fields: string[];
    scope: QueryScope;
    reduce: TReduce;
};

export type QueryTelemetryMetricResult<
    TReduce extends TelemetryMetricReduce,
> = OperationQueryResult<QueryResult<TReduce>>;

export type FrontendAiQueryContractMap = {
    query_lap_analysis_result: (
        args: QueryLapAnalysisResultInput,
    ) => Tool<QueryLapAnalysisResultOutput>;
    query_telemetry_metric: <TReduce extends TelemetryMetricReduce>(
        args: QueryTelemetryMetricArguments<TReduce>,
    ) => Tool<QueryTelemetryMetricResult<TReduce>>;
};

type AssertTrue<TValue extends true> = TValue;
type QueryContractKeysAreExact = (
    [FrontendAiQueryName] extends [keyof FrontendAiQueryContractMap]
        ? [keyof FrontendAiQueryContractMap] extends [FrontendAiQueryName]
            ? true
            : false
        : false
);

export type FrontendAiQueryContractCoverage = AssertTrue<QueryContractKeysAreExact>;

const validateDisplaySpecificResultArguments = (
    args: unknown,
): DisplaySpecificResultInOverlayArguments => {
    const validationMessage = 'display_specific_result_in_overlay requires exactly two non-empty string properties named page_id and result_id.';
    if (!args || typeof args !== 'object' || Array.isArray(args)) {
        throw new InvalidOperationCallError(validationMessage);
    }
    const value = args as Record<string, unknown>;
    const keys = Reflect.ownKeys(value);
    const pageIdProperty = Object.getOwnPropertyDescriptor(value, 'page_id');
    const resultIdProperty = Object.getOwnPropertyDescriptor(value, 'result_id');
    if (
        keys.length !== 2
        || keys.some((key) => key !== 'page_id' && key !== 'result_id')
        || !pageIdProperty
        || !('value' in pageIdProperty)
        || typeof pageIdProperty.value !== 'string'
        || !pageIdProperty.value.trim()
        || !resultIdProperty
        || !('value' in resultIdProperty)
        || typeof resultIdProperty.value !== 'string'
        || !resultIdProperty.value.trim()
    ) {
        throw new InvalidOperationCallError(validationMessage);
    }
    return {
        page_id: pageIdProperty.value,
        result_id: resultIdProperty.value,
    };
};

type FrontendOperationDefinition = {
    readonly name: string;
    readonly kind: OperationKind;
    readonly componentName: string;
    readonly execute: (
        context: FrontendAiCommandContext,
        args: Record<string, any>,
        dispatchNested: WorkflowDispatcher,
        signal?: AbortSignal,
    ) => Operation<OperationExecutionOutput, OperationStatusPayload>;
};

const getDirectory = (context: FrontendAiCommandContext): OperationComponentRefDirectory => {
    if (context.componentRefs) return context.componentRefs;
    throw new ComponentRefUnavailableError(
        'dashboard',
        'The active dashboard component-ref directory is unavailable.',
    );
};

const getComponent = <T,>(context: FrontendAiCommandContext, name: string): T => (
    resolveNamedComponentHandle(getDirectory(context), name) as T
);

const hasOwn = (value: Record<string, unknown>, key: string): boolean => (
    Object.prototype.hasOwnProperty.call(value, key)
);

const isRecord = (value: unknown): value is Record<string, unknown> => (
    Boolean(value) && typeof value === 'object' && !Array.isArray(value)
);

const validateNoArguments = (args: unknown, toolName: string): void => {
    if (!isRecord(args) || Reflect.ownKeys(args).length > 0) {
        throw new InvalidOperationCallError(`${toolName} does not accept arguments.`);
    }
};

const createLiveRangeAbortError = (): Error => {
    const error = new Error('The live range to-do task was aborted.');
    error.name = 'AbortError';
    return error;
};

const displaySpecificResultInOverlay = (
    context: FrontendAiCommandContext,
    args: unknown,
    signal?: AbortSignal,
): ReturnType<AnalysisResultsChartHandle['displaySpecificResultInOverlay']> => {
    const request = validateDisplaySpecificResultArguments(args);
    return getComponent<AnalysisResultsChartHandle>(
        context,
        getSingletonVisualizationComponentName('analysis-results'),
    ).displaySpecificResultInOverlay(request.page_id, request.result_id, signal);
};

const definitionList = Object.freeze([
    {
        name: 'add_event_to_live_range_todo_list',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL,
        execute: (context, args, dispatchNested) => getComponent<WorkflowPanelHandle>(context, OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL)
            .appendLiveRangeTodoList(args as LiveRangeTodoListInput, dispatchNested),
    },
    {
        name: 'create_live_range_todo_list',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL,
        execute: (context, args, dispatchNested) => getComponent<WorkflowPanelHandle>(context, OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL)
            .createLiveRangeTodoList(args as CreateLiveRangeTodoListInput, dispatchNested),
    },
    {
        name: 'add_analysis_result_to_do_list',
        kind: 'tool',
        componentName: getSingletonVisualizationComponentName('analysis-results'),
        execute: (context, args, dispatchNested) => {
            validateNoArguments(args, 'add_analysis_result_to_do_list');
            return getComponent<AnalysisResultsChartHandle>(
                context,
                getSingletonVisualizationComponentName('analysis-results'),
            ).addAnalysisResultToDoList(dispatchNested);
        },
    },
    {
        name: 'display_specific_result_in_overlay',
        kind: 'tool',
        componentName: getSingletonVisualizationComponentName('analysis-results'),
        execute: (context, args, _dispatchNested, signal) => (
            displaySpecificResultInOverlay(context, args, signal)
        ),
    },
    {
        name: 'get_live_range_todo_list',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_RANGE_TODO_LIST,
        execute: (context) => getComponent<LiveRangeTodoListHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_RANGE_TODO_LIST)
            .getForAi(),
    },
    {
        name: 'collect_live_baseline',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_SESSION,
        execute: (context, args) => getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
            .collectLiveBaselineForAi(args),
    },
    {
        name: 'restart_live_baseline',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_SESSION,
        execute: (context) => getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
            .restartLiveBaselineForAi(),
    },
    {
        name: 'analyze_live_recorded_analysis',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_SESSION,
        execute: (context, args) => getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
            .analyzeLiveRecordedAnalysisForAi(args),
    },
    {
        name: 'apply_query_to_lap_analysis_result',
        kind: 'tool',
        componentName: getSingletonVisualizationComponentName('analysis-results'),
        execute: (context, args) => {
            return getComponent<AnalysisResultsChartHandle>(
                context,
                getSingletonVisualizationComponentName('analysis-results'),
            ).applyAnalysisResultQuery(args as ApplyAnalysisResultQueryInput);
        },
    },
    {
        name: 'query_lap_analysis_result',
        kind: 'tool',
        componentName: getSingletonVisualizationComponentName('analysis-results'),
        execute: (context, args) => {
            return getComponent<AnalysisResultsChartHandle>(
                context,
                getSingletonVisualizationComponentName('analysis-results'),
            ).queryLapAnalysisResult(args as QueryLapAnalysisResultInput);
        },
    },
    {
        name: 'create_repeatable_plan',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL,
        execute: (context, args, dispatchNested) => {
            return getComponent<WorkflowPanelHandle>(context, OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL)
                .createRepeatablePlan(args as RepeatablePlanInput, dispatchNested);
        },
    },
    {
        name: 'append_repeatable_plan',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL,
        execute: (context, args, dispatchNested) => getComponent<WorkflowPanelHandle>(context, OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL)
            .appendRepeatablePlan(args as AppendRepeatablePlanInput, dispatchNested),
    },
    {
        name: 'append_procedure_plan',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL,
        execute: (context, args, dispatchNested) => getComponent<WorkflowPanelHandle>(context, OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL)
            .appendProcedurePlan(args as AppendProcedurePlanInput, dispatchNested),
    },
    {
        name: 'advance_plan_step',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.PROCEDURE_PLAN,
        execute: (context, args) => getComponent<ProcedurePlanHandle>(context, OPERATION_COMPONENT_NAMES.PROCEDURE_PLAN)
            .advancePlanStep(typeof args.reason === 'string' ? args.reason : undefined),
    },
    {
        name: 'clear_procedure_plan',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.PROCEDURE_PLAN,
        execute: (context, args) => getComponent<ProcedurePlanHandle>(context, OPERATION_COMPONENT_NAMES.PROCEDURE_PLAN)
            .clearProcedurePlan(typeof args.reason === 'string' ? args.reason : undefined),
    },
    {
        name: 'set_procedure_plan',
        kind: 'workflow',
        componentName: OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL,
        execute: (context, args, dispatchNested) => {
            return getComponent<WorkflowPanelHandle>(context, OPERATION_COMPONENT_NAMES.WORKFLOW_PANEL)
                .createProcedurePlan(args as ProcedurePlanInput, dispatchNested);
        },
    },
    {
        name: 'get_next_corner',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_SESSION,
        execute: (context) => getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
            .getNextCornerForAi(),
    },
    {
        name: 'live_analyze_front_opponent',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_SESSION,
        execute: (context, args) => {
            if (args !== undefined && (!isRecord(args) || Reflect.ownKeys(args).length > 0)) {
                throw new InvalidOperationCallError('live_analyze_front_opponent takes no arguments.');
            }
            return getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
                .analyzeFrontOpponentForAi();
        },
    },
    {
        name: 'query_telemetry_metric',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_SESSION,
        execute: (context, args) => getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
            .queryTelemetryMetricForAi(
                args as QueryTelemetryMetricArguments<TelemetryMetricReduce>,
            ),
    },
    {
        name: 'get_event_log',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.LIVE_SESSION,
        execute: (context, args) => getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
            .getEventLogForAi(args),
    },
    {
        name: 'get_user_summary_map_level',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.USER_SUMMARY,
        execute: (context, args) => getComponent<UserSummaryHandle>(context, OPERATION_COMPONENT_NAMES.USER_SUMMARY)
            .getUserSummaryMapLevel(args),
    },
    {
        name: 'get_available_user_summary_maps',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.USER_SUMMARY,
        execute: (context) => getComponent<UserSummaryHandle>(context, OPERATION_COMPONENT_NAMES.USER_SUMMARY)
            .getAvailableUserSummaryMaps(),
    },
    {
        name: 'search_user_summary_map_level',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.USER_SUMMARY,
        execute: (context, args) => getComponent<UserSummaryHandle>(context, OPERATION_COMPONENT_NAMES.USER_SUMMARY)
            .searchUserSummaryMapLevel(args),
    },
    {
        name: 'run_recorded_ai_analysis',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS,
        execute: (context, args) => getComponent<SessionAnalysisHandle>(context, OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS)
            .runRecordedAnalysisForAi(args),
    },
    {
        name: 'get_recorded_session_analysis',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS,
        execute: (context, args) => getComponent<SessionAnalysisHandle>(context, OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS)
            .getRecordedAnalysisForAi(args),
    },
    {
        name: 'get_recorded_session_context',
        kind: 'tool',
        componentName: OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS,
        execute: (context, args) => getComponent<SessionAnalysisHandle>(context, OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS)
            .getRecordedSessionContextForAi(args),
    },
    {
        name: 'analyze_telemetry',
        kind: 'tool',
        componentName: 'session-mode-analysis',
        execute: (context, args) => context.sessionMode === 'recorded'
            ? getComponent<SessionAnalysisHandle>(context, OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS)
                .analyzeTelemetryForAi(args)
            : getComponent<LiveSessionHandle>(context, OPERATION_COMPONENT_NAMES.LIVE_SESSION)
                .analyzeTelemetryForAi(args),
    },
] as const satisfies readonly FrontendOperationDefinition[]);

type FrontendOperationDefinitionMap = {
    [TDefinition in typeof definitionList[number] as TDefinition['name']]: TDefinition;
};

export type FrontendWorkflowName = {
    [TName in FrontendOperationName]: FrontendOperationDefinitionMap[TName]['kind'] extends 'workflow'
        ? TName : never;
}[FrontendOperationName];

export type FrontendToolName = Exclude<FrontendOperationName, FrontendWorkflowName>;

export type FrontendOperation<TName extends FrontendOperationName> = (
    TName extends FrontendAiQueryName
        ? ReturnType<FrontendAiQueryContractMap[TName]>
        : ReturnType<FrontendOperationDefinitionMap[TName]['execute']> extends Operation<
            infer TResult, infer TStatus, infer TTerminationStatus
        >
            ? FrontendOperationDefinitionMap[TName]['kind'] extends 'workflow'
                ? Workflow<TResult, TStatus, TTerminationStatus>
                : Tool<TResult, TStatus, TTerminationStatus>
            : never
);

type NonQueryAiCommandRegistry = {
    [TName in Exclude<
        FrontendOperationName,
        FrontendAiQueryName | 'display_specific_result_in_overlay' | 'live_analyze_front_opponent'
    >]: (
        args: TName extends keyof WorkflowInputMap ? WorkflowInputMap[TName] : Record<string, unknown>,
    ) => FrontendOperation<TName>;
};

type WorkflowInputMap = {
    set_procedure_plan: ProcedurePlanInput;
    append_procedure_plan: AppendProcedurePlanInput;
    append_repeatable_plan: AppendRepeatablePlanInput;
    create_live_range_todo_list: CreateLiveRangeTodoListInput;
    create_repeatable_plan: RepeatablePlanInput;
    add_event_to_live_range_todo_list: LiveRangeTodoListInput;
};

type RawAiCommandRegistry = NonQueryAiCommandRegistry & FrontendAiQueryContractMap & {
    live_analyze_front_opponent(args?: Record<string, never>): FrontendOperation<'live_analyze_front_opponent'>;
    display_specific_result_in_overlay(
        args: DisplaySpecificResultInOverlayArguments,
    ): FrontendOperation<'display_specific_result_in_overlay'>;
};

export type AiCommandRegistry = {
    [Name in keyof RawAiCommandRegistry]: Name extends FrontendToolName
        ? RawAiCommandRegistry[Name] & ((
            args: ToolCall<{ arguments?: Parameters<RawAiCommandRegistry[Name]>[0] }>,
        ) => ReturnType<RawAiCommandRegistry[Name]>)
        : (args: Name extends keyof WorkflowInputMap ? WorkflowInputMap[Name]
            : WorkflowCall<Name & FrontendWorkflowName, { operations: []; reason?: string }>) => ReturnType<RawAiCommandRegistry[Name]>;
};

const definitions = Object.fromEntries(
    definitionList.map((definition) => [definition.name, definition]),
) as FrontendOperationDefinitionMap;

export const frontendOperationRegistry = definitions;

export const createWorkflowDispatcher = (
    context: FrontendAiCommandContext,
): WorkflowDispatcher => {
    const validate = (name: string): void => {
        if (!Object.prototype.hasOwnProperty.call(definitions, name)) {
            throw new OperationNotRegisteredError(`Operation '${name}' is not registered.`);
        }
    };
    return Object.assign((name: FrontendOperationName, args: Record<string, unknown> = {}, signal?: AbortSignal, caller = context.workflowCaller) => {
        validate(name);
        return dispatchOperation({ ...context, workflowCaller: caller }, name, args, signal);
    }, { validate, workflowCaller: context.workflowCaller });
};

export const createWorkflowToolDispatcher = createWorkflowDispatcher;

const dispatchOperation = (
    context: FrontendAiCommandContext,
    name: string,
    args: Record<string, unknown>,
    signal?: AbortSignal,
    nativeCall = false,
): Tool<OperationExecutionOutput, OperationStatusPayload> | Workflow<OperationExecutionOutput, OperationStatusPayload> => {
    const definition = Object.prototype.hasOwnProperty.call(definitions, name)
        ? definitions[name as FrontendOperationName]
        : undefined;
    try {
        if (signal?.aborted) throw createLiveRangeAbortError();
        context.workflowCaller?.assertAvailable();
        if (!definition) throw new OperationNotRegisteredError(`Operation '${name}' is not registered.`);
        if (nativeCall && definition.kind === 'tool' && isRecord(args) && hasOwn(args, 'tool')) {
            const call = readToolCall(args);
            if (!call || call.name !== name
                || Reflect.ownKeys(call).some((key) => key !== 'name' && key !== 'arguments')
                || (call.arguments !== undefined && !isRecord(call.arguments))) {
                throw new InvalidOperationCallError(`Provide tool with name '${name}' and an arguments object.`);
            }
            args = (call.arguments as Record<string, unknown> | undefined) ?? {};
        } else if (definition.kind === 'workflow'
            && name !== 'set_procedure_plan' && name !== 'create_repeatable_plan'
            && name !== 'add_event_to_live_range_todo_list' && name !== 'create_live_range_todo_list'
            && name !== 'append_procedure_plan' && name !== 'append_repeatable_plan') {
            const call = readWorkflowCall(args, definition.name);
            const supportsReason = name === 'advance_plan_step' || name === 'clear_procedure_plan';
            if (!call || !Array.isArray(call.operations) || call.operations.length !== 0
                || Reflect.ownKeys(call).some((key) => key !== 'name' && key !== 'operations' && !(supportsReason && key === 'reason'))
                || (call.reason !== undefined && typeof call.reason !== 'string')) {
                throw new InvalidOperationCallError(`Provide workflow with name '${name}' and an empty operations list.`);
            }
            args = call.reason !== undefined ? { reason: call.reason } : {};
        }
        if (context.workflowCaller && ['advance_plan_step', 'clear_procedure_plan'].includes(name)) {
            const target = getDirectory(context).findComponentRef(definition.componentName)?.current;
            if (target instanceof WorkflowComponentBase) target.assertCanReplace(context.workflowCaller);
        }
        const dispatchNested = createWorkflowDispatcher(context);
        const result: Operation<OperationExecutionOutput, OperationStatusPayload> = (
            definition.execute(context, args, dispatchNested, signal)
        );
        if (definition.kind === 'tool' && 'kind' in result && result.kind !== 'tool') {
            throw new InvalidOperationCallError(`Tool '${name}' returned a workflow.`);
        }
        const operation = definition.kind === 'workflow' ? asWorkflow(result) : asTool(result);
        if (signal) {
            const abortOperation = () => operation.abort();
            if (signal.aborted) {
                abortOperation();
            } else {
                signal.addEventListener('abort', abortOperation, { once: true });
                operation.notifyTerminated(() => {
                    signal.removeEventListener('abort', abortOperation);
                });
            }
        }
        return operation;
    } catch (error) {
        const operation = createOperationFrom(() => { throw error; }, 'failed');
        return definition?.kind === 'workflow'
            ? asWorkflow(operation, { completed_step_count: 0, stopped_at_step: null }) : asTool(operation);
    }
};

export const createAiCommandRegistry = (
    context: FrontendAiCommandContext,
): AiCommandRegistry => Object.fromEntries(
    definitionList.map((definition) => [
        definition.name,
        (args: Record<string, any>, signal?: AbortSignal, caller?: WorkflowComponentBase<any>, nativeCall = true) => dispatchOperation(
            { ...context, workflowCaller: caller ?? context.workflowCaller },
            definition.name,
            args,
            signal,
            nativeCall,
        ),
    ]),
) as unknown as AiCommandRegistry;

export const isAiCommandName = (name: string): name is FrontendOperationName => (
    Object.prototype.hasOwnProperty.call(definitions, name)
);
